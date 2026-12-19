"""Open expert selection pilot with frozen E4 profiles, R1, R4 and clean R5."""
import argparse
import ctypes
import json
from pathlib import Path
import shutil
import time

import qwen4_e6 as e6
import qwen4_expert_cache as q
import qwen4_pilot as pilot
import start_qwen4_pi as pi
from qwen4_specialization import STUDY, read_json


CATEGORIES = ("PY-FIX", "JSON")
PYTHON = [
    ("def buckets(values): return [list(g) for k,g in groupby(values, key=len)]",
     "Group words by length even when equal lengths are separated. Keep order within groups and "
     "first-seen order of lengths. Example: ['a','bc','d'] -> [['a','d'],['bc']]."),
    ("def has_gap(days): return any(b-a>1 for a,b in zip(days,days[1:]))",
     "days can be a one-pass generator of ascending integer dates. Detect skipped dates. "
     "Empty and singleton inputs have no gap. Use constant auxiliary space."),
    ("def mass(samples): return sum(v*w for v,w in samples) / len(samples)",
     "Return the weighted mean of a list of value and nonnegative weight pairs. "
     "Return None for total weight zero. For [(4,1),(10,2)] expect 8."),
    ("def parts(line): return line.split('=', 2)",
     "Return a tuple of two strings separated by the first equals sign. The right-hand side may "
     "contain more equals signs. A missing separator must raise ValueError. Preserve empty sides."),
    ("def build(rows): return dict.fromkeys(rows, [])",
     "Each distinct bin name needs a separate mutable list. Inserting an item in bin 'north' "
     "must leave bin 'south' empty. Keep insertion order for the keys."),
    ("def descending(scores): return sorted(scores.items(), reverse=True)",
     "Rank players by decreasing numeric score with alphabetical player name for equal scores. "
     "For {'zoe':3,'ali':3,'mo':7} return [('mo',7),('ali',3),('zoe',3)]."),
]
JSON_CASES = [
    ("Basin Fern, reading at 06:10, depth 1.25, turbidity unknown, gates A3 and C7 open.",
     {"basin": "Fern", "time": "06:10", "depth": 1.25, "turbidity": None, "open": ["A3", "C7"]}),
    ("Cancelled rehearsal 83 at hall 009, 17 booked seats and 0 refunds. No replacement date.",
     {"id": 83, "hall": "009", "cancelled": True, "seats": 17, "refunds": 0, "replacement": None}),
    ("Instrument viola, serial V-51, last serviced 2025-04-09. Parts used: bridge, peg. No loan.",
     {"instrument": "viola", "serial": "V-51", "serviced": "2025-04-09", "parts": ["bridge", "peg"], "loan": False}),
    ("Batch F18 has two samples in this order: latex, cotton. Masses in grams 12 and 35. Seal intact.",
     {"batch": "F18", "samples": ["latex", "cotton"], "grams": [12, 35], "sealed": True}),
    ("Train 0042 departed 15:06 from track 3. Delay was minus 2 minutes. No stops were skipped.",
     {"train": "0042", "departure": "15:06", "track": 3, "delay": -2, "skipped": []}),
    ("Print job Z71: 42 pages, double-sided off, paper A5. Operator unspecified, 3 copies.",
     {"job": "Z71", "pages": 42, "duplex": False, "paper": "A5", "operator": None, "copies": 3}),
]


def jobs():
    cases = []
    for i, (code, contract) in enumerate(PYTHON, 1):
        prompt = (f"Repair this Python 3 function.\n{code}\n{contract}\n"
                  "Start with the complete corrected function. Give two short regression checks and "
                  "explain the original defect in one sentence. Stay under 220 tokens.")
        cases.append(("PY-FIX", i, prompt, contract))
    types = {str: "string", int: "integer", bool: "boolean", list: "array", float: "number", type(None): "null"}
    for i, (source, expected) in enumerate(JSON_CASES, 1):
        fields = ", ".join(f"{key} ({types[type(value)]})" for key, value in expected.items())
        prompt = (f"Extract one record from the following note.\n{source}\n"
                  f"Use exactly these keys with these types: {fields}. Keep the source order in arrays. "
                  "Emit only a JSON object. Omit Markdown fences and commentary.")
        cases.append(("JSON", i, prompt, expected))
    registry = (STUDY/"closed.json").read_text(encoding="utf8")
    result = {}
    for category, number, prompt, rubric in cases:
        key = f"X-{category}-{number:02}"
        q.require(q.digest(prompt) not in registry, f"Совпадение ID {key}")
        result[key] = dict(family_id=key, variant_id="base", category=category, prompt=prompt,
                           prompt_sha=q.digest(prompt), rubric=rubric, limit=320)
    q.require(len({job["prompt_sha"] for job in result.values()}) == 12, "Дубликат задания")
    return result


def profiles(out):
    items = e6.profiles(out)
    for category, entry in read_json(e6.DATA/"selection.json")["selected"].items():
        profile = pi.read_profile(e6.DATA/"profiles"/entry["file"], e6.SCHEMA)
        q.require(profile[1] == entry["sha256"] and len(profile[2]) == 2560 and
                  e6.profile_bytes(profile[2]) == 5347737600, f"Список {category}")
        items[category] = profile
    return items


def schedule():
    result = []
    orders = [
        ["P0", "PG", "PD", "PW", "PR"],
        ["PG", "PW", "PR", "PD", "P0"],
        ["PR", "PD", "PW", "P0", "PG"],
        ["PD", "PR", "P0", "PG", "PW"],
    ]
    for i, order in enumerate(orders):
        category = CATEGORIES[i % 2]
        names = dict(P0="P0", PG="PG", PD=category, PW=CATEGORIES[1-i % 2], PR=e6.SEEDS[0])
        keys = [f"X-{category}-{n+1+3*(i//2):02}" for n in range(3)]
        result.append(dict(id=f"{i+1}-{category}", category=category, keys=keys,
                           order=order, profiles=names))
    return result


def collect_load(out, folder, exe, item, tasks, diagnostic):
    rows = []
    start = time.monotonic()
    with q.server(folder, exe, q.MODEL, q.Config(5120), profile=item[0], verify=diagnostic,
                  min_loaded_free=256) as (port, meta):
        e6.check_server(folder, meta)
        q.require(meta["profile_sha"] == item[1] == q.sha(item[0]), "Подмена списка")
        if diagnostic:
            audit = q.audit(folder, item, e6.SCHEMA, True)
            q.require(audit["bytes_us"][0] == e6.profile_bytes(item[2]), "Объём импорта")
            offset = (folder/"slots.bin").stat().st_size
        for job in tasks:
            row = q.measure(port, folder, job["family_id"], job["prompt"], job["limit"], True)
            row["session_s"] = time.monotonic()-start
            q.require(not row["cached"] and row["prompt_sha"] == job["prompt_sha"], "Вход или повтор KV")
            rows.append(row)
            q.save(folder/"measurements.json", rows)
    q.require(meta["exit"] == 0 and not (folder/"routing.mct").exists(), "Завершение сервера")
    if diagnostic:
        data = (folder/"slots.bin").read_bytes()[offset:]
        q.save(folder/"intersection.json", dict(offset=offset, sha=q.sha(folder/"slots.bin"),
                                               overlap=e6.overlaps(data, item[2], rows[0])))
    else:
        q.require(not any((folder/name).exists() for name in ("slots.bin", "resident.csv"))
                  and "seed check:" not in (folder/"engine.log").read_text(encoding="utf8", errors="replace"),
                  "Активен аудит при измерении")
    return rows


def freeze(out, items, tasks, exe):
    files = [Path(__file__), Path(q.__file__), Path(e6.__file__), Path(pilot.__file__),
             STUDY/"expert-transfer.md", STUDY/"protocol.md", STUDY/"closed.json",
             e6.DATA/"selection.json", exe, exe.parent/"llama.dll", out/"preflight.json"]
    hashes = {path.name: q.sha(path) for path in files}
    q.require(hashes["llama.dll"] == read_json(e6.ROOT/"report-data/e6/admission.json")["library"],
              "Другая DLL")
    snapshot = dict(schedule=schedule(), jobs=tasks, sources=hashes,
                    profiles={name: item[1] for name, item in items.items()})
    path = out/"manifest.json"
    if path.exists():
        q.require(read_json(path) == snapshot, "Изменились условия серии")
    else:
        q.save(path, snapshot)


def run(out):
    info = read_json(out/"preflight.json")
    pilot.verify_build(info)
    exe = pi.check_candidate(e6.LAB/"build/candidate", "cf15641df")
    tasks = jobs()
    items = profiles(out)
    freeze(out, items, tasks, exe)
    started = time.time()
    (out/"traces").mkdir(exist_ok=True)
    pilot.observe(out, started)
    finished = {r["family_id"]: r["load_id"] for r in pilot.rows(out/"attempts.jsonl")
                if r["state"] == "accepted"}
    empty = dict(family_id="control", variant_id="empty", prompt=None, limit=1)
    for key, job in [("control", empty), *tasks.items()]:
        if key not in finished:
            pilot.check_resources(out, started)
            pilot.verify_build(info)
            ident = key
            if (out/"traces"/ident).exists():
                ident += "-"+str(time.time_ns())
            pilot.run_one(out, ident, job, [] if key == "control" else prefix)
            finished[key] = ident
        if key == "control":
            prefix = pilot.study.parse_mct((out/"traces"/finished[key]/"routing.mct").read_bytes()).records
    accepted = {r["block"] for r in pilot.rows(out/"blocks.jsonl") if r["state"] == "accepted"}
    for mode in ("R4", "R5"):
        for b in schedule()[:2] if mode == "R4" else schedule():
            block = mode+"-"+b["id"]
            if block in accepted:
                continue
            ident = f"{block}-{time.time_ns()}"
            folder = out/ident
            folder.mkdir()
            diagnostic = mode == "R4"
            order = ["P0", "PG", "PD", "PW"] if diagnostic else b["order"]
            inputs = [tasks[key] for key in b["keys"][:1 if diagnostic else 3]]
            record = dict(block=block, folder=ident, order=order)
            q.append(out/"blocks.jsonl", dict(record, utc=pilot.utc(), state="running"))
            try:
                pilot.observe(out, started)
                for name in order:
                    pilot.verify_build(info)
                    pilot.check_resources(out, started)
                    q.say(f"{block} {name}")
                    item = items[b["profiles"][name]]
                    rows = collect_load(out, folder/name, exe, item, inputs, diagnostic)
                    q.say(f"{block} {name} {rows[-1]['session_s']:.2f} с")
                q.append(out/"blocks.jsonl", dict(record, utc=pilot.utc(), state="accepted"))
            except BaseException as error:
                q.append(out/"blocks.jsonl", dict(record, utc=pilot.utc(), state="excluded", reason=str(error)))
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Каталог серии с полным preflight.json")
    args = parser.parse_args()
    with pi.project_lock():
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            run(args.run.resolve())
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
