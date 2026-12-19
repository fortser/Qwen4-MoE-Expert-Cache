"""Compare equal-byte uniform and per-layer quotas for protected MoE experts."""
import argparse
from collections import Counter
import ctypes
from pathlib import Path
import time

import qwen4_pin as pin
import qwen4_pin_bench as bench
from qwen4_pin import e6, fixed, LAB, pi, pilot, q, read_json, REFERENCE, report, STUDY, transfer
from qwen4_pin_report import contrast


QUOTAS = (2, 4, 8, 16)
POLICIES = ("P0", *(f"{kind}{n}" for n in QUOTAS for kind in "UA"))
PUBLISHED = e6.ROOT / "report-data/pinned/summary.json"


def quota_pairs(weight, quota, groups, slots, minimum):
    uniform, allocated = [], []
    for group, capacity in enumerate(slots):
        layers = {layer for layer, index in groups.items() if index == group}
        budget = quota * len(layers)
        q.require(capacity - budget >= minimum[group], f"Нет резерва в группе {group}")
        ranked = sorted((pair for pair in weight if pair[0] in layers and weight[pair] > 0),
                        key=lambda pair: (-round(weight[pair], 12), *pair))
        seen = Counter()
        for pair in ranked:
            if seen[pair[0]] < quota:
                uniform.append(pair)
                seen[pair[0]] += 1
        q.require(set(seen) == layers and all(n == quota for n in seen.values()),
                  f"Недостаточно обучающих ID в группе {group}")
        allocated.extend(ranked[:budget])
    return uniform, allocated


def profiles(out):
    published = read_json(PUBLISHED)["profiles"]["hashes"]
    training = pin.training_jobs()
    items, index = {}, {}

    def store(name, pairs):
        path = out / (name + ".csv")
        content = "".join(f"{layer},{expert}\n" for layer, expert in sorted(pairs))
        digest = q.digest(content)
        if path.exists():
            q.require(q.sha(path) == digest, f"Изменён CSV {name}")
        else:
            q.write_ids(out, name, pairs)
        if pairs:
            items[name] = pi.read_profile(path, e6.SCHEMA)
        else:
            items[name] = path, digest, set()
        q.require(items[name][1] == digest and items[name][2] == set(pairs), f"Неверный CSV {name}")
        index[name] = dict(sha256=digest, slots=len(pairs), imported_mib=e6.profile_bytes(pairs)/q.MIB,
                           layer_slots=[sum(layer == i for layer, _ in pairs) for i in sorted(e6.GROUP)])

    store("P0", [])
    minimum = [max(row[4] for row in e6.SCHEMA if row[0] == g) for g in range(len(e6.SLOTS))]
    for category in transfer.CATEGORIES:
        weight = Counter()
        jobs = [job for job in training.values() if job["category"] == category]
        q.require(len(jobs) == 6, f"Неполный рейтинг {category}")
        for job in sorted(jobs, key=lambda row: row["family_id"]):
            routes = pin.training_routes(job)
            steps, remainder = divmod(len(routes), len(e6.GROUP))
            q.require(steps and not remainder, "Неполные шаги E4")
            weight.update({pair: count/steps/len(jobs) for pair, count in pilot.study.frequencies(routes).items()})
        for n in QUOTAS:
            uniform, allocated = quota_pairs(weight, n, e6.GROUP, e6.SLOTS, minimum)
            q.require(e6.profile_bytes(uniform) == e6.profile_bytes(allocated), "Изменился объём профиля")
            store(f"{category}-U{n}", uniform)
            store(f"{category}-A{n}", allocated)
        q.require(index[f"{category}-U8"]["sha256"] == published[f"{category}-F"], "U8 отличается от №48")
    fixed(out / "profiles.json", index)
    return items, index


def schedule():
    blocks = transfer.schedule()
    diagnostics = [dict(block, id="R4-"+block["id"], keys=block["keys"][:1],
                        order=["U16", "A16"]) for block in blocks[:2]]
    order = list(POLICIES)
    shifted = order[4:] + order[:4]
    timing = [dict(block, id="R5-"+block["id"], order=seq)
              for block, seq in zip(blocks, (order, shifted, order[::-1], shifted[::-1]))]
    for block in diagnostics + timing:
        block.pop("profiles")
    return diagnostics + timing


def load_results(out, plan, items, jobs, traces, index):
    audits, sessions = [], []
    events = [row for row in pilot.rows(out / "blocks.jsonl") if row["state"] == "accepted"]
    accepted = {row["block"]: row for row in events}
    q.require(len(events) == len(accepted), "Двойная приёмка блока")
    q.require(accepted.keys() <= {block["id"] for block in plan}, "Внеплановый блок")
    for block in plan:
        if block["id"] not in accepted:
            continue
        folder = out / accepted[block["id"]]["folder"]
        audit = block["id"].startswith("R4-")
        tasks = [jobs[k] for k in block["keys"]]
        loads = {}
        for policy in block["order"]:
            data, details = verify_load(folder, policy, items[profile_name(block, policy)], tasks, traces, audit)
            if audit:
                audits.append(dict(block=block["id"], policy=policy, **details))
            else:
                data["misses"] = sum(row["timings"]["moe_cache_misses"] for row in data["rows"])
                data["rows"] = [{k: row[k] for k in ("task", "input", "output", "finish", "response_sha",
                                                     "ttft", "total", "decode", "strict_json")}
                                for row in data["rows"]]
                loads[policy] = data
        if not audit:
            sessions.append(dict(block=block["id"], category=block["category"], loads=loads))
    comparisons = [(name, "P0") for name in POLICIES[1:]] + [(f"A{n}", f"U{n}") for n in QUOTAS]
    q.save(out / "summary.json", dict(run=out.name, engine=pilot.TARGET["revision"], profiles=index,
           audits=audits, sessions=sessions, accepted=list(accepted),
           comparisons=[contrast(sessions, a, b) for a, b in comparisons] if sessions else []))


def profile_name(block, policy):
    return "P0" if policy == "P0" else f"{block['category']}-{policy}"


def verify_load(folder, policy, item, tasks, traces, audit):
    path = folder / policy
    _, digest, ids = item
    data = report.read_load(path, ids, tasks, digest, audit)
    meta = read_json(path / "load.json")
    q.require(("Q4LAB_PIN" in meta["env"]) == (policy != "P0"), "Режим закрепления при проверке")
    for row in data["rows"]:
        ref, _ = traces[row["task"]]
        q.require((row["input"], row["output"], row["response_sha"]) ==
                  (ref["input"], ref["output"], ref["response_sha256"]), "Не совпал эталонный ответ")
        q.require(row["strict_json"] is not False, "Ошибка проверки JSON")
    details = None
    if audit:
        checks = [row for row in pilot.rows(folder / "audit.jsonl") if row["load"] == policy]
        q.require(len(checks) == 1, "Неполный аудит")
        row = data["rows"][0]
        details = report.inspect_load(path, ids, row, traces[row["task"]], checks[0])
        q.require(details["alignment"] and details["alignment"]["mismatches"] == 0,
                  "Не совпали маршруты диагностической загрузки")
        details["checked_frames"] = bench.verify_protection(path, ids)
    return data, details


def run(out, prepare_only=False, verify_only=False):
    items, index = profiles(out)
    plan = schedule()
    jobs = transfer.jobs()
    reference = read_json(REFERENCE / "manifest.json")
    q.require(jobs == reference["jobs"], "Изменён контрольный корпус")
    _, traces = report.routes(REFERENCE, reference, report.load_profiles(REFERENCE, reference))
    q.require(traces.keys() == jobs.keys(), "Нет эталонов для части заданий")
    exe = bench.binary_check()
    files = (Path(__file__), Path(pin.__file__), Path(bench.__file__), Path(report.__file__),
             Path(q.__file__), Path(transfer.__file__), STUDY / "pin-quotas.md", STUDY / "protocol.md",
             STUDY / "closed.json", exe, LAB / "llama.dll", LAB / "ggml-cuda.dll", PUBLISHED)
    fixed(out / "plan.json", dict(blocks=plan, files={p.name: q.sha(p) for p in files},
                                  inputs={k: j["prompt_sha"] for k, j in jobs.items()},
                                  reference={k: row["response_sha256"] for k, (row, _) in traces.items()},
                                  profiles=index))
    if prepare_only:
        return
    if verify_only:
        load_results(out, plan, items, jobs, traces, index)
        return
    info = read_json(e6.ROOT / "results" / read_json(PUBLISHED)["run"] / "preflight.json")
    pilot.verify_build(info)
    fixed(out / "preflight.json", info)
    previous = {row["block"]: row for row in pilot.rows(out / "blocks.jsonl")}
    started = time.time()
    for block in plan:
        key = block["id"]
        last = previous.get(key, {})
        if last.get("state") == "accepted":
            continue
        if last.get("state") == "running":
            q.append(out / "blocks.jsonl", dict(last, state="excluded", utc=pilot.utc(), reason="Прерванный процесс"))
        folder = out / f"{key}-{time.time_ns()}"
        folder.mkdir()
        event = dict(block=key, folder=folder.name, parent=last.get("folder"))
        q.append(out / "blocks.jsonl", dict(event, utc=pilot.utc(), state="running"))
        try:
            pilot.observe(out, started)
            audit = key.startswith("R4-")
            tasks = [jobs[task] for task in block["keys"]]
            for policy in block["order"]:
                pilot.verify_build(info)
                pilot.check_resources(out, started)
                q.require(bench.binary_check() == exe, "Изменился движок")
                q.say(f"{key} {policy}")
                item = items[profile_name(block, policy)]
                bench.measure(folder / policy, exe, item, policy != "P0", tasks, audit)
                verify_load(folder, policy, item, tasks, traces, audit)
        except BaseException as error:
            q.append(out / "blocks.jsonl", dict(event, utc=pilot.utc(), state="excluded", reason=str(error)))
            raise
        q.append(out / "blocks.jsonl", dict(event, utc=pilot.utc(), state="accepted"))
        load_results(out, plan, items, jobs, traces, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--prepare", action="store_true")
    stages.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = args.run.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.prepare or args.verify:
        run(out, args.prepare, args.verify)
    else:
        with pi.project_lock():
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            try:
                run(out)
            finally:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
