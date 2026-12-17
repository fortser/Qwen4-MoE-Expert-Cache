"""Recheck E6 loads and export aggregate evidence without prompts or answers."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import qwen4_e6 as e6
from qwen4_expert_cache import require, save, sha
from qwen4_specialization import read_json


def checked_load(folder, result, manifest, jobs):
    meta = read_json(folder / "load.json")
    e6.check_server(folder, meta)
    policy = result["policy"]
    require(meta["exit"] == 0 and "conflict" not in meta and meta["load_s"] == result["load_s"],
            f"Загрузка {folder.name}")
    require(meta["profile_sha"] == manifest["profiles"].get(policy), "Подмена профиля")
    if policy != "stock":
        require(sha(folder / "ids.csv") == meta["profile_sha"], "Подмена импортированного CSV")
    require(result["rows"] == read_json(folder / "measurements.json"), "Расхождение измерений")
    queries = e6.questions(result["block"], jobs)
    require(len(result["rows"]) == len(queries), "Число ответов")
    for row, (task, prompt, limit) in zip(result["rows"], queries):
        response = folder / f"{task}_{limit}.txt"
        text = response.read_text(encoding="utf8")
        require(task == row["task"] and limit == row["limit"] and e6.q.digest(prompt) == row["prompt_sha"]
                and e6.q.digest(text) == row["response_sha"] and row["cached"] == 0,
                f"Вход или ответ {response.name}")
    require(result["horizon_s"] == result["rows"][:3][-1]["session_s"], "Граница сессии")
    return dict(block=result["block"], policy=policy, ready_s=result["ready_s"],
                load_s=result["load_s"], horizon_s=result["horizon_s"],
                peak_mib=meta["peak_mib"], min_ram_mib=meta["min_ram_mib"])


def admission(folder, result, audit):
    pairs = {tuple(map(int, line.split(","))) for line in
             (folder / "ids.csv").read_text(encoding="ascii").splitlines()}
    checked = list(map(int, audit["checked"][0])) if pairs else [0, 0, 0]
    require(not audit["missing"] and not audit["extra"] and audit["resident"] == sorted(map(list, pairs))
            and checked == [3*len(pairs), 0, 0] and audit["bytes_us"][0] == e6.profile_bytes(pairs),
            "Аудит импорта")
    data = (folder / "slots.bin").read_bytes()
    width, first = next(e6.slot_frames(data))
    require(first == pairs and width == 2, "Исходный снимок перед внутренней пробой")
    # Exclude only the initial two-token probe. The reader skips sync markers.
    frame_bytes = 8 + 4*sum(e6.SLOTS)
    overlap = e6.overlaps(data[frame_bytes:], pairs, result["rows"][0])
    require(result["overlap"] == read_json(folder / "intersection.json") == overlap, "Снимки R4")
    return dict(pairs=len(pairs), checked=checked, bytes=audit["bytes_us"][0],
                import_us=audit["bytes_us"][1], overlap=result["overlap"])


def summarize(run):
    manifest = read_json(run / "manifest.json")
    for name, value in manifest["files"].items():
        require(sha(run / "sources" / name) == value, f"Изменён снимок {name}")
    jobs = read_json(run / "jobs.json")
    audit_path = run / "audit.jsonl"
    audits = {r["load"]: r for r in e6.pilot.rows(audit_path)} if audit_path.exists() else {}
    blocks = e6.pilot.rows(run / "blocks.jsonl")
    require(len(blocks) <= len(manifest["schedule"]), "Лишний блок")
    # The first runner stopped at the format check before committing the third pair.
    if len(blocks) < len(manifest["schedule"]) and manifest["schedule"][len(blocks)][0] == "control_2":
        name, order = manifest["schedule"][len(blocks)]
        verified = {r["folder"] for r in e6.pilot.rows(run / "attempts.jsonl") if r["status"] == "verified"}
        if all(f"{name}_{policy}" in verified for policy in order):
            pair = {policy: read_json(run / f"{name}_{policy}" / "result.json") for policy in order}
            blocks.append(dict(block=name, results=pair))
    loads, controls, contrasts = [], [], defaultdict(list)
    timings = []
    for block, (name, order) in zip(blocks, manifest["schedule"]):
        results = block["results"]
        require(name == block["block"] and list(results) == order, "Порядок испытаний")
        for policy, result in results.items():
            folder = run / f"{name}_{policy}"
            require(result == read_json(folder / "result.json") and result["policy"] == policy
                    and result["block"] == name, "Результат блока")
            entry = checked_load(folder, result, manifest, jobs)
            if name.startswith(("small", "admit_")):
                entry.update(admission(folder, result, audits[folder.name]))
            else:
                require(not (folder / "resident.csv").exists() and not (folder / "slots.bin").exists(),
                        "Аудит активен")
            loads.append(entry)
        if name.startswith("control_"):
            grades = {key: e6.grade_control(run / f"{name}_{key}", value) for key, value in results.items()}
            controls.append(grades)
            for entry in loads[-2:]:
                rows = grades[entry["policy"]]["rows"]
                entry["choices"] = [r["quality"] for r in rows]
                entry["format"] = [r["format_pass"] for r in rows]
                entry["answers"] = [r["response_sha"] for r in rows]
        if name.startswith("pilot_"):
            category = name.split("_")[1]
            for policy, result in results.items():
                rows = result["rows"]
                label = "PD" if policy == category else "PR" if policy in e6.SEEDS else policy
                if label != "PD":
                    contrasts[label].append(1-results[category]["horizon_s"]/result["horizon_s"])
                timings.append(dict(block=name, policy=label, horizon_s=result["horizon_s"],
                    five_s=rows[-1]["session_s"], decode=[r["decode"] for r in rows],
                    ttft=[r["ttft"] for r in rows], uploaded_mib=[r["uploaded_mib"] for r in rows],
                    tasks=[r["task"] for r in rows], seconds=[r["total"] for r in rows],
                    tokens=[r["output"] for r in rows], finish=[r["finish"] for r in rows],
                    answers=[r["response_sha"] for r in rows]))
    ratios = [b["P0"]["horizon_s"]/b["stock"]["horizon_s"] for b in controls]
    answers = defaultdict(set)
    for item in timings:
        for task, digest in zip(item["tasks"], item["answers"]):
            answers[task].add(digest)
    by_policy = {}
    for label in sorted({r["policy"] for r in timings}):
        group = [r for r in timings if r["policy"] == label]
        by_policy[label] = dict(blocks=len(group), median_session_s=median(r["horizon_s"] for r in group),
                                median_decode=median(rate for r in group for rate in r["decode"][:3]),
                                median_requests_s=median(sum(r["seconds"][:3]) for r in group))
    return dict(run=run.name, revision=manifest["plan"]["target"]["revision"],
                library=manifest["binary"]["llama.dll"], completed_blocks=len(blocks),
                planned_blocks=len(manifest["schedule"]), loads=loads, control_ratios=ratios,
                by_policy=by_policy, distinct_responses={task:len(values) for task, values in answers.items()},
                pilot=timings, contrasts={key:dict(savings=values, median=median(values),
                    wins=sum(x > 0 for x in values)) for key, values in contrasts.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summary = summarize(args.run)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(args.out, summary)
    print(len(summary["loads"]), "loads", summary["control_ratios"], summary["contrasts"])
