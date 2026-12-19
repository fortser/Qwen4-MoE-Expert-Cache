"""Verify pinned expert residency, then compare the same DLL without instrumentation."""
import argparse
import ctypes
from pathlib import Path
import re
import struct
import time

import qwen4_pin as pin
from qwen4_pin import e6, fixed, LAB, pi, pilot, q, read_json, REFERENCE, STUDY, transfer


def profiles(out):
    result = {}
    for name, expected in read_json(out/"profiles.json")["hashes"].items():
        path = out/(name+".csv")
        q.require(q.sha(path) == expected, f"Изменён профиль {name}")
        if name == "P0":
            q.require(path.stat().st_size == 0, "Непустой P0")
            result[name] = path, expected, set()
        else:
            item = pi.read_profile(path, e6.SCHEMA)
            q.require(len(item[2]) == 40*pin.QUOTA and e6.profile_bytes(item[2]) == 668467200,
                      "Неверная квота профиля")
            result[name] = item
    return result


def profile_name(category, policy):
    return "P0" if policy == "P0" else category+"-"+policy[0]


def binary_check():
    exe = pi.check_candidate(LAB, "cf15641df")
    metadata = read_json(LAB/"pin-build.json")
    q.require(q.sha(LAB/"ggml-cuda.dll") == metadata["cuda"] and
              q.sha(LAB.parent/"src/ggml/src/ggml-cuda/moe-cache.cu") == metadata["kernel"] and
              q.sha(LAB.parent/"src/src/llama-moe-cache.cpp") == read_json(LAB/"build.json")["patched"],
              "Изменена сборка с защитой")
    return exe


def schedule():
    blocks = []
    for mode in ("R4", "R5"):
        for i, b in enumerate(transfer.schedule()):
            if mode == "R4" and i >= 2:
                continue
            order = ["M", "MP", "FP"] if mode == "R4" else pin.ORDERS[i]
            keys = b["keys"][:1] if mode == "R4" else b["keys"]
            blocks.append(dict(id=mode+"-"+b["id"], mode=mode, category=b["category"], keys=keys, order=order))
    return blocks


def verify_protection(folder, keys):
    data = (folder/"slots.bin").read_bytes()
    frame = struct.Struct(f"<q{sum(e6.SLOTS)}i")
    q.require(len(data) >= frame.size and len(data) % frame.size == 0, "Повреждены снимки слотов")
    initial = frame.unpack_from(data)[1:]
    protected = {i: key for i, key in enumerate(initial) if key >= 0}
    q.require(set(protected.values()) == {layer*256+expert for layer, expert in keys}
              and len(protected) == len(keys), "Исходный состав отличается от профиля")
    for number, values in enumerate(frame.iter_unpack(data)):
        q.require(all(values[i+1] == key for i, key in protected.items()),
                  f"Защищённый ID вытеснен в снимке {number}")
    return len(data)//frame.size


def measure(folder, exe, item, protected, jobs, audit):
    start = time.monotonic()
    rows = []
    with q.server(folder, exe, q.MODEL, q.Config(5120), profile=item[0], verify=audit,
                  pin_profile=protected, min_loaded_free=256) as (port, meta):
        e6.check_server(folder, meta)
        q.require(meta["profile_sha"] == item[1] == q.sha(item[0]), "Профиль изменился")
        log = (folder/"engine.log").read_text(encoding="utf8", errors="replace")
        backends = re.findall(r"loaded CUDA backend from (.*ggml-cuda\.dll)", log)
        q.require(backends and all(Path(p).resolve() == LAB/"ggml-cuda.dll" for p in backends),
                  "Не та библиотека CUDA")
        pins = re.findall(r"Q4LAB pinned: (\d+) slots", log)
        q.require(pins == ([str(len(item[2]))] if protected else []), "Режим закрепления не подтверждён")
        if audit:
            result = q.audit(folder, item, e6.SCHEMA, True)
            q.require(result["bytes_us"][0] == e6.profile_bytes(item[2]), "Объём импорта")
            offset = (folder/"slots.bin").stat().st_size
        for job in jobs:
            row = q.measure(port, folder, job["family_id"], job["prompt"], job["limit"], True)
            row["session_s"] = time.monotonic()-start
            rows.append(row)
            q.save(folder/"measurements.json", rows)
            q.require(row["cached"] == 0 and row["prompt_sha"] == job["prompt_sha"], "Повтор KV или другой вход")
    q.require(meta["exit"] == 0 and not (folder/"routing.mct").exists(), "Сбой при завершении замера")
    if audit:
        data = (folder/"slots.bin").read_bytes()[offset:]
        checked = verify_protection(folder, item[2]) if protected else 0
        q.save(folder/"intersection.json", dict(offset=offset, sha=q.sha(folder/"slots.bin"),
               overlap=e6.overlaps(data, item[2], rows[0]), checked_frames=checked))
    else:
        q.require(not any((folder/name).exists() for name in ("slots.bin", "resident.csv")),
                  "Активна диагностика при измерении")
    q.say(f"{folder.name} · {rows[-1]['session_s']:.2f} с, {sum(r['timings']['moe_cache_misses'] for r in rows)} промахов")
    return [(r["input"], r["output"], r["response_sha"]) for r in rows]


def run(out):
    info = read_json(out/"preflight.json")
    pilot.verify_build(info)
    items = profiles(out)
    exe = binary_check()
    jobs = transfer.jobs()
    q.require(jobs == read_json(REFERENCE/"manifest.json")["jobs"], "Изменены задания проверки")
    plan = schedule()
    files = [Path(__file__), Path(pin.__file__), Path(q.__file__), Path(transfer.__file__),
             STUDY/"pinned.md", LAB/"llama.dll", LAB/"ggml-cuda.dll", out/"profiles.json"]
    fixed(out/"bench.json", dict(plan=plan, job_hashes={k: j["prompt_sha"] for k, j in jobs.items()},
                                 files={p.name: q.sha(p) for p in files}))
    previous = {r["block"]: r for r in pilot.rows(out/"blocks.jsonl")}
    start = time.time()
    for block in plan:
        key = block["id"]
        last = previous.get(key, {})
        if last.get("state") == "accepted":
            continue
        folder = out/f"{key}-{time.time_ns()}"
        folder.mkdir()
        record = dict(block=key, folder=folder.name, parent=last.get("folder"))
        q.append(out/"blocks.jsonl", dict(record, utc=pilot.utc(), state="running"))
        try:
            pilot.observe(out, start)
            first = None
            for policy in block["order"]:
                pilot.verify_build(info)
                pilot.check_resources(out, start)
                q.require(binary_check() == exe, "Изменился движок")
                q.say(f"{key} {policy}")
                profile = items[profile_name(block["category"], policy)]
                result = measure(folder/policy, exe, profile, policy in ("MP", "FP"),
                                 [jobs[j] for j in block["keys"]], block["mode"] == "R4")
                if first is None:
                    first = result
                q.require(result == first, "Различаются выходы парного блока")
            q.append(out/"blocks.jsonl", dict(record, utc=pilot.utc(), state="accepted"))
        except BaseException as error:
            q.append(out/"blocks.jsonl", dict(record, utc=pilot.utc(), state="excluded", reason=str(error)))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    with pi.project_lock():
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            run(args.run.resolve())
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
