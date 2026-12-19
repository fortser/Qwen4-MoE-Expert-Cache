"""Summarize matched GPU measurements and held-out coverage of baseline misses."""
import argparse
from pathlib import Path
import shutil
from statistics import mean, median

import qwen4_pin as pin
import qwen4_pin_bench as bench
from qwen4_pin import e6, pilot, q, read_json, REFERENCE, report, transfer


def misses_by_step(folder, records):
    snapshots = e6.slot_frames((folder/"slots.bin").read_bytes())
    steps = len(records)//40
    before = [keys for width, keys in snapshots if width][-steps:]
    q.require(len(before) == steps, "Не хватает снимков P0")
    result = []
    for i, keys in enumerate(before):
        selected = {(layer, expert) for layer, ids in records[40*i:40*(i+1)] for expert in ids}
        result.append(selected-keys)
    return result


def displacement(before, after, pinned):
    q.require(len(before) == len(after), "Непарные шаги")
    saved = sum(len(a-b) for a, b in zip(before, after))
    added = sum(len(b-a) for a, b in zip(before, after))
    saved_in_list = sum(len((a-b) & pinned) for a, b in zip(before, after))
    q.require(not any(row & pinned for row in after), "Промах защищённого эксперта")
    return dict(saved=saved, added=added, net_saved=saved-added, saved_in_list=saved_in_list)


def coverage(items, traces):
    reference = read_json(REFERENCE/"summary.json")
    admitted = {r["block"]: r for r in pilot.rows(REFERENCE/"blocks.jsonl") if r["state"] == "accepted"}
    result = {}
    for b in transfer.schedule()[:2]:
        name = b["category"]
        key = b["keys"][0]
        folder = REFERENCE/admitted["R4-"+b["id"]]["folder"]/"P0"
        misses = [pair for row in misses_by_step(folder, traces[key][1]) for pair in row]
        q.require(len(misses) == reference["miss_changes"][key]["baseline_misses"], "Смена контрольной трассы")
        profiles = {k: items[name+"-"+k][2] for k in ("F", "M")}
        queries = [report.coverage(records, profiles) for task, (_, records) in traces.items()
                   if task.startswith("X-"+name+"-")]
        q.require(len(queries) == 6, "Неполная категория")
        result[name] = dict(overlap=len(profiles["F"] & profiles["M"]), task=key, baseline_misses=len(misses),
                            miss_coverage={k: sum(pair in ids for pair in misses)/len(misses)
                                           for k, ids in profiles.items()},
                            coverage={k: mean(row[k] for row in queries) for k in profiles})
    return result


def contrast(sessions, candidate, baseline):
    pairs = []
    for b in sessions:
        a, c = b["loads"][baseline], b["loads"][candidate]
        pairs.append(dict(block=b["block"], saving=1-c["session_s"]/a["session_s"],
                          queries_saving=1-c["queries_s"]/a["queries_s"],
                          misses_saved=a["misses"]-c["misses"],
                          traffic_saved_mib=report.traffic_mib(a)-report.traffic_mib(c)))
    return dict(candidate=candidate, baseline=baseline, pairs=pairs,
                wins=sum(p["saving"] > 0 for p in pairs),
                medians={k: median(p[k] for p in pairs)
                         for k in ("saving", "queries_saving", "misses_saved", "traffic_saved_mib")})


def summarize(out):
    items = bench.profiles(out)
    reference = read_json(REFERENCE/"manifest.json")
    _, traces = report.routes(REFERENCE, reference, report.load_profiles(REFERENCE, reference))
    result = dict(run=out.name, engine=pilot.TARGET["revision"], quota=pin.QUOTA,
                  profiles=read_json(out/"profiles.json"), prediction=coverage(items, traces))
    if not (out/"bench.json").exists():
        return result
    plan = read_json(out/"bench.json")
    q.require(plan["plan"] == bench.schedule(), "Расписание изменено")
    q.require(q.sha(out/"profiles.json") == plan["files"]["profiles.json"], "Изменён индекс профилей")
    q.require(plan["job_hashes"] == {k: r["prompt_sha"] for k, r in reference["jobs"].items()},
              "Изменились запросы")
    result["build"] = {k: v for k, v in plan["files"].items() if k.endswith(".dll")}
    jobs = transfer.jobs()
    audits, sessions, transitions = [], [], {}
    accepted = set()
    for event in pilot.rows(out/"blocks.jsonl"):
        if event["state"] != "accepted":
            continue
        key = event["block"]
        q.require(key not in accepted, "Двойная приёмка")
        accepted.add(key)
        block = next(b for b in plan["plan"] if b["id"] == key)
        diagnostic = block["mode"] == "R4"
        folder = out/event["folder"]
        checks = {row["load"]: row for row in pilot.rows(folder/"audit.jsonl")}
        tasks = [jobs[k] for k in block["keys"]]
        loads = {}
        first = None
        for policy in block["order"]:
            path = folder/policy
            _, digest, ids = items[bench.profile_name(block["category"], policy)]
            data = report.read_load(path, ids, tasks, digest, diagnostic)
            protected = policy in ("MP", "FP")
            meta = read_json(path/"load.json")
            q.require(("Q4LAB_PIN" in meta["env"]) == protected, "Режим защиты")
            observed = [(r["input"], r["output"], r["finish"], r["response_sha"]) for r in data["rows"]]
            if first is None:
                first = observed
            q.require(first == observed, "Нарушена сопоставимость ответов")
            for row in data["rows"]:
                ref = traces[row["task"]][0]
                row["same_output"] = row["response_sha"] == ref["response_sha256"]
            if diagnostic:
                row = data["rows"][0]
                details = report.inspect_load(path, ids, row, traces[row["task"]], checks[policy])
                checked = bench.verify_protection(path, ids) if protected else 0
                audits.append(dict(task=row["task"], policy=policy, checked_frames=checked, **details))
                continue
            data["misses"] = sum(r["timings"]["moe_cache_misses"] for r in data["rows"])
            data["rows"] = [{k: r[k] for k in ("task", "input", "output", "finish", "ttft", "total",
                                                "hit_rate", "uploaded_mib", "decode", "strict_json", "same_output")}
                            for r in data["rows"]]
            loads[policy] = data
        if diagnostic:
            task = tasks[0]["family_id"]
            records = traces[task][1]
            aligned = {row["policy"] for row in audits if row["task"] == task and
                       row["alignment"] and row["alignment"]["mismatches"] == 0}
            if {"M", "MP"} <= aligned:
                ids = items[block["category"]+"-M"][2]
                transitions[task] = displacement(misses_by_step(folder/"M", records),
                                                  misses_by_step(folder/"MP", records), ids)
        else:
            sessions.append(dict(block=key, loads=loads))
    comparisons = [contrast(sessions, name, base) for name, base in
                   (("MP", "P0"), ("MP", "M"), ("MP", "FP"), ("FP", "F"), ("FP", "P0"), ("M", "F"))] if sessions else []
    result.update(audits=audits, transitions=transitions, sessions=sessions, comparisons=comparisons)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    data = summarize(args.run.resolve())
    q.save(args.run/"summary.json", data)
    print(data["prediction"])
    if args.publish:
        q.require(len(data["audits"]) == 6 and len(data["sessions"]) == 4, "Незавершённая серия")
        dest = e6.ROOT/"report-data/pinned"
        dest.mkdir(exist_ok=True)
        for name, expected in data["profiles"]["hashes"].items():
            if name == "P0":
                continue
            path = dest/(name+".csv")
            if not path.exists():
                shutil.copyfile(args.run/path.name, path)
            q.require(q.sha(path) == expected, f"Изменён опубликованный CSV {name}")
        q.save(dest/"summary.json", data)
