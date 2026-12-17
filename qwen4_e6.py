"""E6. Admit E4 profiles on the GPU, then time the same DLL without audit."""
import argparse
import re
import shutil
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import qwen4_e4 as e4
import qwen4_e6_build as build
import qwen4_expert_cache as q
import qwen4_pilot as pilot
import start_qwen4_pi as pi
from qwen4_expert_cache import append, require, save, sha
from qwen4_specialization import ROOT, STUDY, read_json

LAB = ROOT / "results/e6-lab"
DATA = ROOT / "report-data/e4"
SCHEMA = [tuple(row) for row in read_json(pi.DEFAULT_PROFILE.with_name("readback.json"))["geometry"]]
GROUP = {layer: group for group, layer, *_ in SCHEMA}
SIZES = pilot.PLAN["code0"]["expert_bytes"]
SLOTS = pilot.PLAN["code0"]["device_slots"]
CATEGORIES = ("PY-FIX", "AGENT")
SEEDS = ("PR20261215", "PR20261216", "PR20261217")
POLICIES = ("PG", *CATEGORIES, *SEEDS)


def profiles(out):
    folder = DATA / "profiles"
    selection = read_json(DATA / "selection.json")
    require(sha(folder / "index.json") == selection["profile_index_sha256"], "Изменён индекс E4")
    index = read_json(folder / "index.json")
    items = {"PG": selection["unknown"]}
    items.update({c: selection["selected"][c] for c in CATEGORIES})
    items.update({name: index["profiles"]["PY-FIX"][name] for name in SEEDS})
    result = {}
    for name, item in items.items():
        profile = pi.read_profile(folder / item["file"], SCHEMA)
        require(profile[1] == item["sha256"] and len(profile[2]) == 2560, "Профиль E4 " + name)
        require(profile_bytes(profile[2]) == index["bytes_per_profile"], "Размер E4")
        result[name] = profile
    require(len({entry[1] for entry in result.values()}) == len(items), "Дубликат профиля")
    result["P0"] = q.write_ids(out, "P0", [])
    for name, ids in (("edge", (0, 255)), ("inner", (1, 254))):
        pairs = []
        for group in range(len(SLOTS)):
            layers = sorted(layer for layer in GROUP if GROUP[layer] == group)
            pairs.extend((layer, expert) for layer in (layers[0], layers[-1]) for expert in ids)
        result[name] = pi.read_profile(q.write_ids(out, name, pairs)[0], SCHEMA)
    return result


def profile_bytes(pairs):
    return sum(SIZES[GROUP[layer]] for layer, expert in pairs)


def slot_frames(data):
    frame = struct.Struct(f"<q{sum(SLOTS)}i")
    require(data and len(data) % frame.size == 0, "Неполный снимок R4")
    for width, *keys in frame.iter_unpack(data):
        pairs = set()
        offset = 0
        for group, count in enumerate(SLOTS):
            for key in keys[offset:offset+count]:
                if key == -1:
                    continue
                pair = divmod(key, 256)
                require(GROUP.get(pair[0]) == group and pair not in pairs, "Повреждён слот R4")
                pairs.add(pair)
            offset += count
        yield width, pairs


def overlaps(data, initial, row):
    frames = list(slot_frames(data))
    active = [(width, pairs) for width, pairs in frames if width]
    steps = row["output"] - 1
    boundary = len(active) - steps
    require(boundary > 0 and sum(w for w, _ in active[:boundary]) == row["input"]
            and all(w > 0 for w, _ in active[:boundary])
            and all(w == 1 for w, _ in active[boundary:]) and frames[-1][0] == 0,
            "Нарушены границы префилла или декода R4")
    points = {"ready": active[0][1], "end": frames[-1][1]}
    for step in (0, 8, 32, 64):
        if step <= steps:
            points[f"decode_{step}"] = active[boundary+step][1] if step < steps else frames[-1][1]
    return {name: dict(occupied=len(pairs), common=len(initial & pairs),
                       common_bytes=profile_bytes(initial & pairs)) for name, pairs in points.items()}


def schedule():
    blocks = [("geometry", ["stock"]), ("small", ["P0", "edge", "inner"])]
    for repeat in range(2):
        order = POLICIES if repeat == 0 else reversed(POLICIES)
        blocks.extend((f"admit_{repeat}_{name}", [name]) for name in order)
    for i in range(3):
        blocks.append((f"control_{i}", ["P0", "stock"] if i == 1 else ["stock", "P0"]))
    orders = ("ABCD", "BDAC", "CADB", "DCBA")
    for i, seed in enumerate(SEEDS):
        for j, category in enumerate(CATEGORIES):
            labels = dict(zip("ABCD", ("P0", seed, "PG", category)))
            blocks.append((f"pilot_{category}_{i}", [labels[key] for key in orders[(2*i+j) % 4]]))
    return blocks


def questions(block, jobs):
    if block.startswith("pilot_"):
        _, category, index = block.split("_")
        other = CATEGORIES[1 - CATEGORIES.index(category)]
        order = [(category, (int(index)+i) % 6 + 1) for i in range(3)]
        order += [(other, int(index)+1), (category, int(index)+4)]
    elif block.startswith("control_"):
        return [("code8", q.CODE[8] + " Answer with the correct letter first, then explain briefly.", 128),
                ("agent8", q.AGENT[8] + " Answer with the correct letter first, then explain briefly.", 128)]
    elif block.startswith("admit_"):
        _, repeat, name = block.split("_")
        category = name if name in CATEGORIES else CATEGORIES[int(repeat)]
        order = [(category, 1+int(repeat))]
    else:
        return [("probe", "What is the capital of Japan? Answer in one short English sentence.", 32)]
    ids = [f"E4-{category}-{i:02}" for category, i in order]
    return [(key, jobs[key]["prompt"], 384) for key in ids]


def check_server(folder, meta):
    actual = meta["actual"]
    template = read_json(folder / "props.json")["chat_template"]
    require(pilot.TARGET["sha256"]["tokenizer.chat_template"] in (q.digest(template), q.digest(template+"\n")),
            "Шаблон отличается от GGUF")
    require(actual["device_lookup"] == ["16", "8", "16"] and not actual["direct_io"]
            and actual["ctx"] == 120064 and [int(row[2]) for row in actual["groups"]] == SLOTS
            and not meta["trace"] and not meta["background"], "Конфигурация E6")


def launch(folder, block, name, items, jobs, candidate):
    queries = questions(block, jobs)
    diagnostic = block.startswith(("small", "admit_"))
    started = time.monotonic()
    profile = items.get(name)
    exe = candidate if profile else q.BIN / "llama-server.exe"
    path = profile[0] if profile else None
    rows = []
    with q.server(folder, exe, q.MODEL, q.Config(5120), profile=path, verify=diagnostic) as (port, meta):
        check_server(folder, meta)
        ready = time.monotonic() - started
        if profile:
            require(meta["profile_sha"] == profile[1] == sha(path), "Изменился CSV")
        if diagnostic:
            audit = q.audit(folder, profile, SCHEMA, True)
            require(audit["bytes_us"][0] == profile_bytes(profile[2]), "Объём импорта R4")
            offset = (folder / "slots.bin").stat().st_size if (folder / "slots.bin").exists() else 0
        for task, prompt, limit in queries:
            row = q.measure(port, folder, task, prompt, limit, True)
            row["session_s"] = time.monotonic() - started
            require(row["cached"] == 0, "Повтор KV")
            rows.append(row)
            save(folder / "measurements.json", rows)
    require(meta["exit"] == 0 and "conflict" not in meta and not (folder / "routing.mct").exists(),
            "Сбой сервера E6")
    summary = dict(block=block, policy=name, ready_s=ready, load_s=meta["load_s"],
                   horizon_s=rows[min(2, len(rows)-1)]["session_s"], rows=rows)
    if diagnostic:
        data = (folder / "slots.bin").read_bytes()[offset:]
        summary["overlap"] = overlaps(data, profile[2], rows[0])
        save(folder / "intersection.json", summary["overlap"])
    else:
        require(not any((folder / f).exists() for f in ("resident.csv", "slots.bin"))
                and "seed check:" not in (folder / "engine.log").read_text(encoding="utf8", errors="replace"),
                "Аудит активен при измерении")
    save(folder / "result.json", summary)
    return summary


def control_choice(text):
    line = text.strip().partition("\n")[0].strip(" \t#*")
    match = re.fullmatch(r"(?:Answer:\s*)?([AB])\.?", line)
    return match[1] if match else None


def grade_control(folder, result):
    grades = []
    for row in result["rows"]:
        answer = (folder / f"{row['task']}_{row['limit']}.txt").read_text(encoding="utf8")
        require(q.digest(answer) == row["response_sha"], "Изменился ответ контроля")
        key = {"code8": "code", "agent8": "agent"}[row["task"]]
        correct = control_choice(answer) == q.ANSWERS[key][0]
        grades.append(dict(row, format_pass=row["quality"], quality=correct))
    return dict(result, rows=grades)


def check_control(blocks):
    ratios = []
    for block in blocks:
        stock, empty = block["stock"], block["P0"]
        require(all(r["quality"] for r in stock["rows"] + empty["rows"]), "Ошибка ответа R0/P0")
        ratios.append(empty["horizon_s"] / stock["horizon_s"])
    require(len(ratios) == 3 and 0.9 <= median(ratios) <= 1.1, f"Нестабильный контроль {ratios}")
    return ratios


def freeze(out, items, jobs, candidate, info, plan):
    inputs = [STUDY / name for name in ("manifest.json", "protocol.md", "closed.json",
                                        "validation.txt", "e6_snapshot.inc", "e6.md")]
    inputs += [Path(module.__file__) for module in (q, pilot, e4, pi, build, e4.corpus, pilot.study)]
    inputs += [Path(__file__), DATA / "selection.json", DATA / "profiles/index.json"]
    (out / "sources").mkdir()
    for path in inputs:
        shutil.copyfile(path, out / "sources" / path.name)
    save(out / "preflight.json", info)
    save(out / "jobs.json", jobs)
    save(out / "manifest.json", dict(utc=pilot.utc(), schedule=plan, plan=pilot.PLAN,
         profiles={name: item[1] for name, item in items.items()},
         files={path.name: sha(path) for path in inputs},
         binary={path.name: sha(path) for path in candidate.parent.iterdir() if path.is_file()}))


def prior_admission(previous, out, candidate, items, jobs):
    """Verify completed R4 before starting a new series of controls and timings."""
    import qwen4_e6_report as report

    original = read_json(previous / "manifest.json")
    require(original["binary"] == {path.name: sha(path) for path in candidate.parent.iterdir() if path.is_file()}
            and original["profiles"] == {name: item[1] for name, item in items.items()}
            and read_json(previous / "jobs.json") == jobs and original["plan"] == pilot.PLAN,
            "Различаются сборка, план, задания или профили")
    summary = report.summarize(previous)
    completed = [(r["block"], r["policy"]) for r in summary["loads"]]
    expected = [(block, name) for block, order in schedule() if not block.startswith(("control_", "pilot_"))
                for name in order]
    require(completed[:len(expected)] == expected, "Нет полного допуска R4")
    save(out / "prior.json", dict(run=previous.name, manifest_sha256=sha(previous / "manifest.json"),
                                  admission=summary["loads"][:len(expected)]))


def run(out, items, jobs, setup, previous=None):
    candidate = pi.check_candidate(LAB / "build/candidate", "cf15641df")
    source = LAB / "build/src/src/llama-moe-cache.cpp"
    metadata = read_json(candidate.parent / "build.json")
    require(sha(source) == metadata["patched"] and metadata["source"] ==
            pilot.TARGET["sha256"]["llama-moe-cache.cpp"], "Сборка E6")
    info = read_json(setup) if setup else q.preflight(q.MODEL, True)
    pilot.verify_build(info)
    plan = schedule()
    if previous:
        prior_admission(previous, out, candidate, items, jobs)
        plan = [(block, order) for block, order in plan if block.startswith(("control_", "pilot_"))]
    freeze(out, items, jobs, candidate, info, plan)
    started = time.time()
    pilot.observe(out, started)
    controls = []
    for block, order in plan:
        pilot.verify_build(info)
        results = {}
        for name in order:
            pilot.check_resources(out, started)
            folder = out / f"{block}_{name}"
            q.say(folder.name)
            record = dict(block=block, policy=name, folder=folder.name)
            append(out / "attempts.jsonl", dict(**record, utc=pilot.utc(), status="running"))
            try:
                results[name] = launch(folder, block, name, items, jobs, candidate)
            except Exception as error:
                append(out / "attempts.jsonl", dict(**record, utc=pilot.utc(), status="excluded", error=str(error)))
                raise
            append(out / "attempts.jsonl", dict(**record, utc=pilot.utc(), status="verified"))
        if block.startswith("control_"):
            controls.append({name: grade_control(out / f"{block}_{name}", result)
                             for name, result in results.items()})
        append(out / "blocks.jsonl", dict(block=block, results=results))
        if block == "control_2":
            save(out / "control.json", check_control(controls))
    q.say("E6 завершён, требуется оценка ответов по рубрикам")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--setup", type=Path, help="Полный preflight текущей серии")
    parser.add_argument("--after-admission", type=Path, help="Повторно сверить R4 и запустить R0/R5")
    args = parser.parse_args()
    pilot.study.verify_code0()
    jobs = {r["family_id"]: r for r in e4.validation_jobs()
            if r["category"] in CATEGORIES and r["variant_id"] == "base"}
    out = ROOT / "results" / datetime.now(timezone.utc).strftime("qwen4_e6_%Y%m%dT%H%M%S%fZ")
    out.mkdir()
    print(out, flush=True)
    items = profiles(out)
    for block, order in schedule():
        questions(block, jobs)
    print("E6:", {name: len(item[2]) for name, item in items.items()}, flush=True)
    if not args.check:
        with pi.project_lock():
            run(out, items, jobs, args.setup, args.after_admission)
