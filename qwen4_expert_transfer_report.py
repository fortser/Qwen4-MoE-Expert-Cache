"""Verify expert transfer evidence and publish prompt-free aggregates."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import struct
from statistics import mean, median

import qwen4_expert_transfer as study
from qwen4_expert_transfer import e6, pilot, q, read_json


def load_profiles(out, manifest):
    selection = read_json(e6.DATA/"selection.json")
    index = read_json(e6.DATA/"profiles/index.json")
    paths = {k: e6.DATA/"profiles"/v["file"] for k, v in selection["selected"].items()}
    paths["PG"] = e6.DATA/"profiles"/selection["unknown"]["file"]
    paths[e6.SEEDS[0]] = e6.DATA/"profiles"/index["profiles"]["PY-FIX"][e6.SEEDS[0]]["file"]
    paths["P0"] = out/"P0.csv"
    result = {}
    for name, path in paths.items():
        q.require(q.sha(path) == manifest["profiles"][name], f"Изменился профиль {name}")
        ids = {tuple(map(int, line.split(","))) for line in path.read_text(encoding="ascii").splitlines()}
        q.require(len(ids) == (0 if name == "P0" else 2560), f"Размер {name}")
        result[name] = ids
    return result


def coverage(records, profiles):
    counts = pilot.study.frequencies(records)
    total = sum(counts.values())
    q.require(total == 8*len(records) and total > 0, "Неполный декод")
    return {name: sum(count for pair, count in counts.items() if pair in ids)/total
            for name, ids in profiles.items()}


def strict_json(text, expected):
    def unique_object(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Повтор поля JSON")
        return dict(pairs)

    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except ValueError:
        return False
    return json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True)


def routes(out, manifest, profiles):
    finished = {r["family_id"]: r["load_id"] for r in pilot.rows(out/"attempts.jsonl")
                if r["state"] == "accepted"}
    empty = pilot.study.parse_mct((out/"traces"/finished["control"]/"routing.mct").read_bytes()).records
    rows, traces = [], {}
    for key, job in manifest["jobs"].items():
        if key not in finished:
            continue
        folder = out/"traces"/finished[key]
        summary = read_json(folder/"routing.json")
        row = read_json(folder/"request.json")
        q.require(summary["sha256"] == q.sha(folder/"routing.mct") and
                  job["prompt_sha"] == row["prompt_sha256"] and
                  row["response_sha256"] == q.sha(folder/"response.txt"), f"Изменена трасса {key}")
        trace = pilot.study.parse_mct((folder/"routing.mct").read_bytes())
        log = (folder/"engine.log").read_text(encoding="utf8", errors="replace")
        records = pilot.decode(trace, empty, row, pilot.prompt_blocks(log, row["input"]))
        q.require(q.digest(json.dumps(records)) == summary["routing_sha256"], "Подмена границ декода")
        traces[key] = (row, records)
        scores = coverage(records, profiles)
        category = job["category"]
        others = [scores[c] for c in pilot.PLAN["classes"] if c != category]
        rows.append(dict(task=key, category=category, steps=len(records)//40, coverage=scores,
                         early_steps=min(len(records)//40, 32), early=coverage(records[:32*40], profiles),
                         best_other=max(others), mean_other=mean(others),
                         rank=1+sum(x > scores[category] for x in others)))
    return rows, traces


def compare_frames(active, final, initial, records):
    """An ID seen at every sampled boundary can still have been reloaded within a prefill."""
    steps = len(records)//40
    boundary = len(active)-steps
    q.require(steps > 0 and boundary > 0, "Нет разметки декода")
    resident = initial.copy()
    for _, keys in active[:boundary]:
        resident.intersection_update(keys)
    seen = set()
    detail = []
    mismatches = 0
    for i, (_, before) in enumerate(active[boundary:]):
        after = active[boundary+i+1][1] if i+1 < steps else final
        resident.intersection_update(before)
        required = {(layer, expert) for layer, ids in records[40*i:40*(i+1)] for expert in ids}
        q.require(len(required) == 320, "Длина маршрута")
        predicted = required-before
        added = after-before
        mismatches += len(predicted ^ added)
        seen.update(required & resident)
        detail.append(dict(added=len(added), predicted=len(predicted), present=len(required & before),
                           continuous=len(resident), distinct_used=len(seen)))
    return dict(mismatches=mismatches, windows=[
        dict(begin=start+1, end=min(end, steps), newly_present=sum(x["added"] for x in detail[start:end]),
             hits_if_aligned=sum(x["present"] for x in detail[start:end]) if not mismatches else None,
             continuous_at_start=detail[start]["continuous"],
             distinct_used_to_end=detail[min(end, steps)-1]["distinct_used"] if not mismatches else None)
        for start, end in ((0, 8), (8, 32), (32, steps)) if start < steps])


def stable_slots(raw, offset, steps, records=None, slots=sum(e6.SLOTS)):
    """Upper bound on original copies, requiring the same key in the same physical slot."""
    frame = struct.Struct(f"<q{slots}i")
    q.require(len(raw) % frame.size == offset % frame.size == 0, "Смещение слотов")
    original = frame.unpack_from(raw)[1:]
    live = {i for i, key in enumerate(original) if key != -1}
    active = [i for i in range(offset, len(raw), frame.size) if frame.unpack_from(raw, i)[0]]
    q.require(0 < steps < len(active), "Отсутствуют шаги декода")
    decode = {pos: i for i, pos in enumerate(active[-steps:])}
    used = set()
    prefill = []
    snapshots = []
    for pos in range(0, len(raw), frame.size):
        width, *keys = frame.unpack_from(raw, pos)
        live = {i for i in live if keys[i] == original[i]}
        if pos < offset or not width:
            continue
        if pos not in decode:
            prefill.append(dict(next_input=width, same_slots=len(live)))
            continue
        i = decode[pos]
        if i in (0, 8, 32):
            snapshots.append(dict(step=i, same_slots=len(live)))
        if records is not None:
            requested = {layer*256+x for layer, ids in records[40*i:40*(i+1)] for x in ids}
            used.update(requested.intersection(original[j] for j in live))
    return dict(prefill=prefill, decode=snapshots, end=len(live),
                distinct_requested_while_stable=len(used) if records is not None else None)


def inspect_load(folder, profile, row, trace, audit):
    raw = (folder/"slots.bin").read_bytes()
    saved = read_json(folder/"intersection.json")
    q.require(q.sha(folder/"slots.bin") == saved["sha"] and next(e6.slot_frames(raw))[1] == profile,
              "Снимок импорта не совпал")
    q.require(not audit["missing"] and not audit["extra"] and audit["bytes_us"][0] == e6.profile_bytes(profile)
              and set(map(tuple, audit["resident"])) == profile, "Неполный импорт")
    if profile:
        q.require(list(map(int, audit["checked"][0])) == [3*len(profile), 0, 0], "Ошибка матриц R4")
    data = raw[saved["offset"]:]
    overlap = e6.overlaps(data, profile, row)
    q.require(saved["overlap"] == overlap, "Изменились снимки")
    frames = list(e6.slot_frames(data))
    source, records = trace
    match = source["response_sha256"] == row["response_sha"] and source["output"] == row["output"]
    alignment = compare_frames([(w, s) for w, s in frames if w], frames[-1][1], profile, records) if match else None
    aligned = alignment is not None and alignment["mismatches"] == 0
    stability = stable_slots(raw, saved["offset"], row["output"]-1, records if aligned else None)
    return dict(overlap=overlap, same_as_trace=match, alignment=alignment,
                stability=stability, verified_matrices=3*len(profile),
                import_mib=audit["bytes_us"][0]/q.MIB, import_us=audit["bytes_us"][1])


def compare_misses(folder, records, profile):
    """Compare the same requested ID at the same step, conditional on R1/R4 alignment."""
    steps = len(records)//40
    states = {}
    for name in ("P0", "PD"):
        frames = e6.slot_frames((folder/name/"slots.bin").read_bytes())
        states[name] = [pairs for width, pairs in frames if width][-steps:]
    totals = defaultdict(int)
    for i in range(steps):
        requested = {(layer, expert) for layer, ids in records[40*i:40*(i+1)] for expert in ids}
        empty = requested - states["P0"][i]
        selected = requested - states["PD"][i]
        totals["choices"] += len(requested)
        totals["in_profile"] += len(requested & profile)
        totals["baseline_misses"] += len(empty)
        totals["baseline_misses_in_profile"] += len(empty & profile)
        totals["miss_to_hit"] += len(empty-selected)
        totals["hit_to_miss"] += len(selected-empty)
    return dict(totals)


def read_load(folder, item, tasks, profile_sha, diagnostic):
    meta = read_json(folder/"load.json")
    e6.check_server(folder, meta)
    q.require(meta["exit"] == 0 and not meta.get("conflict") and
              q.sha(folder/"ids.csv") == profile_sha == meta["profile_sha"], f"Загрузка {folder.name}")
    rows = read_json(folder/"measurements.json")
    q.require(len(rows) == len(tasks), "Число ответов")
    for r, job in zip(rows, tasks):
        path = folder/f"{r['task']}_{r['limit']}.txt"
        text = path.read_text(encoding="utf8")
        q.require(r["task"] == job["family_id"] and r["limit"] == job["limit"] and r["cached"] == 0
                  and q.digest(text) == r["response_sha"]
                  and r["prompt_sha"] == job["prompt_sha"], "Несовпадение задания или ответа")
        r["strict_json"] = strict_json(text, job["rubric"]) if job["category"] == "JSON" else None
    if not diagnostic:
        q.require(not any((folder/name).exists() for name in ("resident.csv", "slots.bin", "routing.mct")),
                  "Диагностика в R5")
    log = (folder/"engine.log").read_text(encoding="utf8", errors="replace")
    warm = re.findall(r"filled the MoE cache for 40 layers with ([\d.]+) MiB of experts in ([\d.]+) s", log)
    imported_mib = e6.profile_bytes(item)/q.MIB
    q.require(len(warm) == 1 and warm[0][0] == f"{imported_mib:.2f}",
              "Движок не подтвердил объём импорта")
    bulk = re.findall(r"large batches: \d+ experts uploaded, ([\d.]+) MiB", log)
    q.require(len(bulk) == 1, "Не найдена подкачка большого префилла")
    device = re.findall(r"device lookups .*?uploaded = ([\d.]+) MiB", log)
    small = sum(r["uploaded_mib"] for r in rows)
    q.require(len(device) == 1 and abs(float(device[0])-small) < 1, "Не совпадает трафик малых батчей")
    return dict(policy=folder.name, load_s=meta["load_s"], session_s=rows[-1]["session_s"],
                import_s=float(warm[0][1]), queries_s=sum(r["total"] for r in rows),
                min_free_mib=min(r["free"] for r in pilot.rows(folder/"resources.jsonl") if "free" in r),
                bulk_uploaded_mib=float(bulk[0]), small_uploaded_mib=small,
                imported_mib=imported_mib, rows=rows)


def traffic_mib(load):
    return load["small_uploaded_mib"]+load["bulk_uploaded_mib"]+load["imported_mib"]


def contrasts(blocks):
    result = {}
    for name in ("P0", "PG", "PW", "PR"):
        values = []
        for b in blocks:
            pd, other = b["loads"]["PD"], b["loads"][name]
            values.append(dict(block=b["block"], session_saving=1-pd["session_s"]/other["session_s"],
                               queries_saving=1-pd["queries_s"]/other["queries_s"],
                               traffic_saved_mib=traffic_mib(other)-traffic_mib(pd),
                               by_request=[dict(hit_delta_pp=100*(r["hit_rate"]-s["hit_rate"]),
                                                small_saved_mib=s["uploaded_mib"]-r["uploaded_mib"],
                                                time_saving=1-r["total"]/s["total"])
                                           for r, s in zip(pd["rows"], other["rows"])]))
        if values:
            result[name] = dict(pairs=values, wins=sum(v["session_saving"] > 0 for v in values),
                                median_traffic_saved_mib=median(v["traffic_saved_mib"] for v in values),
                                median_queries_saving=median(v["queries_saving"] for v in values),
                                median_saving=median(v["session_saving"] for v in values))
    return result


def summarize(out):
    manifest = read_json(out/"manifest.json")
    q.require(manifest["schedule"] == study.schedule() and manifest["jobs"] == study.jobs(),
              "Изменились открытые задания или расписание")
    profiles = load_profiles(out, manifest)
    q.require(q.sha(out/"preflight.json") == manifest["sources"]["preflight.json"], "Изменился манифест стенда")
    for name, digest in manifest["sources"].items():
        if name.endswith((".py", ".md")) and (out/"sources").exists():
            q.require(q.sha(out/"sources"/name) == digest, f"Изменился снимок {name}")
    scores, traces = routes(out, manifest, profiles)
    audits, sessions = [], []
    miss_changes = {}
    responses = defaultdict(set)
    matched_trace = 0
    completed = set()
    for event in pilot.rows(out/"blocks.jsonl"):
        if event["state"] != "accepted":
            continue
        key = event["block"]
        q.require(key not in completed, "Повторный блок")
        completed.add(key)
        block = next(b for b in manifest["schedule"] if key[3:] == b["id"])
        diagnostic = key.startswith("R4-")
        expected = ["P0", "PG", "PD", "PW"] if diagnostic else block["order"]
        q.require(event["order"] == expected, "Изменён порядок")
        folder = out/event["folder"]
        checks = {r["load"]: r for r in pilot.rows(folder/"audit.jsonl")}
        tasks = [manifest["jobs"][k] for k in block["keys"][:1 if diagnostic else 3]]
        loads = {}
        for name in expected:
            profile = block["profiles"][name]
            data = read_load(folder/name, profiles[profile], tasks, manifest["profiles"][profile], diagnostic)
            for row in data["rows"]:
                responses[row["task"]].add(row["response_sha"])
                reference = traces[row["task"]][0]
                if (row["response_sha"] == reference["response_sha256"] and
                        all(row[field] == reference[field] for field in ("input", "output", "finish"))):
                    matched_trace += 1
            if diagnostic:
                audits.append(dict(task=block["keys"][0], policy=name, **inspect_load(
                    folder/name, profiles[profile], data["rows"][0], traces[block["keys"][0]], checks[name])))
            else:
                data["rows"] = [{k: row[k] for k in ("task", "input", "output", "finish", "ttft", "total",
                                                       "decode", "hit_rate", "uploaded_mib", "strict_json")} for row in data["rows"]]
                loads[name] = data
        if diagnostic:
            current = [a for a in audits if a["task"] == block["keys"][0] and a["policy"] in ("P0", "PD")]
            if len(current) == 2 and all(a["alignment"] and not a["alignment"]["mismatches"] for a in current):
                miss_changes[block["keys"][0]] = compare_misses(
                    folder, traces[block["keys"][0]][1], profiles[block["category"]])
        else:
            sessions.append(dict(block=key, category=block["category"], loads=loads))
    return dict(run=out.name, engine=pilot.TARGET["revision"], library=manifest["sources"]["llama.dll"],
                coverage=scores, audits=audits, miss_changes=miss_changes, sessions=sessions, contrasts=contrasts(sessions),
                profile_sha256={name: manifest["profiles"][name] for name in profiles},
                responses_matching_trace=matched_trace,
                answer_variants={key: len(values) for key, values in responses.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    result = summarize(args.run)
    q.save(args.run/"summary.json", result)
    counts = tuple(len(result[key]) for key in ("coverage", "audits", "sessions"))
    if args.publish:
        q.require(counts == (12, 8, 4), "Серия ещё не завершена")
        dest = e6.ROOT/"report-data/expert-transfer"
        dest.mkdir(exist_ok=True)
        q.save(dest/"summary.json", result)
    print("Трассы, аудиты, блоки скорости", counts)
