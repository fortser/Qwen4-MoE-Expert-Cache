"""Small protected profiles ranked by measured misses or router frequency."""
import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path
import re
import time

import qwen4_expert_transfer as transfer
import qwen4_expert_transfer_report as report
from qwen4_expert_transfer import e6, pi, pilot, q, read_json, STUDY


E4 = e6.ROOT/"results/qwen4_e4_20261216T162447Z"
REFERENCE = e6.ROOT/"results/qwen4_experts_20261218T090238Z"
LAB = e6.ROOT/"results/pin-lab/candidate"
ORDERS = [
    ["P0", "F", "MP", "M", "FP"], ["F", "M", "FP", "MP", "P0"],
    ["FP", "MP", "M", "P0", "F"], ["MP", "FP", "P0", "F", "M"],
]
QUOTA = 8


def fixed(path, data):
    if path.exists():
        q.require(data == read_json(path), f"Изменились условия {path.name}")
    else:
        q.save(path, data)


def training_jobs():
    jobs = {j["family_id"]: j for j in e6.e4.validation_jobs()
            if j["variant_id"] == "base" and j["category"] in transfer.CATEGORIES}
    for row in pilot.rows(E4/"validated.jsonl"):
        if row["family_id"] in jobs and row["variant_id"] == "base":
            job = jobs[row["family_id"]]
            q.require(job["prompt_sha256"] == row["prompt_sha256"], "Изменён вход E4")
            job.update(load=row["load_id"], routing_sha=row["routing_sha256"])
    q.require(len(jobs) == 12 and all("load" in j for j in jobs.values()), "Неполная выборка E4")
    return jobs


def training_routes(job):
    folder = E4/"traces"/job["load"]
    info = read_json(folder/"routing.json")
    path = folder/"routing.mct"
    q.require(q.sha(path) == info["sha256"], "Подмена MCT")
    trace = pilot.study.parse_mct(path.read_bytes())
    records = pilot.study.decode_window(trace, start_record=info["start_record"], generated=info["output"])
    q.require(q.digest(json.dumps(records)) == job["routing_sha"], "Маршруты E4 изменены")
    return records


def measure_misses(raw, row, records):
    frames = list(e6.slot_frames(raw))
    active = [(w, pairs) for w, pairs in frames if w]
    e6.overlaps(raw, set(), row)
    q.require(len(records) == 40*(row["output"]-1) and row["output"] > 1, "Длина декода E4")
    match = report.compare_frames(active, frames[-1][1], set(), records)
    q.require(match["mismatches"] == 0, "Новые ключи в слотах расходятся с маршрутом")
    states = [pairs for _, pairs in active[-(row["output"]-1):]]+[frames[-1][1]]
    misses = Counter()
    for before, after in zip(states, states[1:]):
        misses.update(after-before)
    return misses


def select(counters, quota=QUOTA):
    weighted = Counter()
    for counts, steps in counters:
        q.require(steps > 0, "Нет измеренных шагов")
        weighted.update({pair: count/steps/len(counters) for pair, count in counts.items()})
    result = []
    for layer in range(40):
        pairs = [p for p in weighted if p[0] == layer and weighted[p] > 0]
        pairs.sort(key=lambda p: (-round(weighted[p], 12), p[1]))
        q.require(len(pairs) >= quota, f"Недостаточно ID в слое {layer}")
        result.extend(pairs[:quota])
    return result


def train_session(folder, exe, item, jobs):
    rows = []
    with q.server(folder, exe, q.MODEL, q.Config(5120), profile=item[0], verify=True,
                  min_loaded_free=256) as (port, meta):
        e6.check_server(folder, meta)
        q.audit(folder, item, e6.SCHEMA, True)
        for job in jobs:
            offset = (folder/"slots.bin").stat().st_size
            row = q.measure(port, folder, job["family_id"], job["prompt"], job["limit"], True)
            q.require(row["cached"] == 0, "Повтор входа при обучении")
            rows.append(dict(row, offset=offset, end=(folder/"slots.bin").stat().st_size))
            q.save(folder/"measurements.json", rows)
    q.require(meta["exit"] == 0, "Ошибка завершения R4")
    q.save(folder/"complete.json", dict(slots=q.sha(folder/"slots.bin"), rows=q.sha(folder/"measurements.json")))


def train(out, info):
    exe = pi.check_candidate(e6.LAB/"build/candidate", "cf15641df")
    q.require(q.sha(exe.parent/"llama.dll") == read_json(REFERENCE/"manifest.json")["sources"]["llama.dll"],
              "Изменена обучающая DLL")
    jobs = training_jobs()
    fixed(out/"training.json", dict(jobs=jobs, quota=QUOTA, protocol=q.sha(STUDY/"pinned.md")))
    start = time.time()
    empty = q.write_ids(out, "P0", [])
    stats = []
    hashes = {"P0": empty[1]}
    for category in transfer.CATEGORIES:
        frequency, missing = [], []
        for group in range(2):
            tasks = [jobs[f"E4-{category}-{i+1+group*3:02}"] for i in range(3)]
            name = f"train-{category}-{group}"
            completed = list(out.glob(f"{name}-*/complete.json"))
            if not completed:
                pilot.observe(out, start)
                pilot.verify_build(info)
                folder = out/f"{name}-{time.time_ns()}"
                q.say(folder.name)
                train_session(folder, exe, empty, tasks)
            else:
                q.require(len(completed) == 1, "Повторная сессия обучения")
                folder = completed[0].parent
            done = read_json(folder/"complete.json")
            q.require(done == dict(slots=q.sha(folder/"slots.bin"), rows=q.sha(folder/"measurements.json")),
                      "Изменены результаты обучения")
            raw = (folder/"slots.bin").read_bytes()
            rows = read_json(folder/"measurements.json")
            q.require(len(rows) == 3, "Число запросов")
            for job, row in zip(tasks, rows):
                ref = read_json(E4/"traces"/job["load"]/"request.json")
                q.require(row["task"] == job["family_id"] and row["response_sha"] == ref["response_sha256"]
                          and row["input"] == ref["input"], "Не совпал ответ E4 "+job["family_id"])
                records = training_routes(job)
                misses = measure_misses(raw[row["offset"]:row["end"]], row, records)
                steps = row["output"]-1
                frequency.append((pilot.study.frequencies(records), steps))
                missing.append((misses, steps))
                stats.append(dict(task=row["task"], steps=steps, misses=sum(misses.values()), load=folder.name))
                q.say(f"{row['task']} · {steps} шагов, {sum(misses.values())} промахов")
        for key, counts in (("F", frequency), ("M", missing)):
            name = category+"-"+key
            chosen = select(counts)
            q.require(e6.profile_bytes(chosen) == 668467200, "Неверный бюджет")
            hashes[name] = q.write_ids(out, name, chosen)[1]
    fixed(out/"profiles.json", dict(hashes=hashes, training=stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--stage", choices=["train"], required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    info = read_json(run/"preflight.json")
    pilot.verify_build(info)
    with pi.project_lock():
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            train(run, info)
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
