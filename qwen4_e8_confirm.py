"""Independent open confirmation and project-cluster uncertainty for E8."""
from dataclasses import asdict, dataclass
import math
import random
from statistics import mean, median

import qwen4_e8 as e8
import qwen4_expert_cache as q
from qwen4_e8_inputs import identify, user_message
from qwen4_e8_selection import STOCK, block


@dataclass(frozen=True)
class Scenario:
    project: str
    module: str
    function: str
    contract: str
    cases: str
    failure: str


LEAF = "leaf-index"
PHOTO = "photo-ledger"
SCENARIOS = (
    Scenario(LEAF, "exports/labels", "def labels(rows): return sorted(set(rows))",
             "Keep collection order and repeated labels. Return a fresh list.",
             "['b','a','b'] -> ['b','a','b'], [] -> []", "duplicate label vanished"),
    Scenario(PHOTO, "store/entries", "def thumbnail(value, fallback): return value if value else fallback",
             "Only a missing value (None) requests fallback. Width zero is intentional.",
             "(0,64) -> 0, (None,64) -> 64", "skipped thumbnails reappeared"),
    Scenario(PHOTO, "preview/rotate", "def heading(angle): return abs(angle) % 360",
             "Map signed integer angles into [0,360) preserving orientation.",
             "-90 -> 270, 720 -> 0", "negative rotation mirrored"),
    Scenario(LEAF, "taxonomy/genus", "def genus(label): return label.split(' ')[0]",
             "Take the first word ignoring whitespace. Empty or blank labels give None.",
             "'  Acer rubrum' -> 'Acer', '  ' -> None", "leading tab in genus"),
    Scenario(LEAF, "storage/trays", "def tray(index, size): return index // size + 1",
             "Labels and tray numbers are one-based positive integers. Size is positive.",
             "(10,10) -> 1, (11,10) -> 2", "tenth voucher moved to next tray"),
    Scenario(PHOTO, "delivery/names", "def stem(filename): return filename.split('.')[0]",
             "Remove the last suffix. Keep leading dots on hidden names with no extension.",
             "'a.v1.jpg' -> 'a.v1', '.sample' -> '.sample'", "version missing in delivery name"),
    Scenario(PHOTO, "catalog/search", "def match(title, query): return query in title",
             "Case-insensitive Unicode substring match, including full case folding.",
             "('Straße','STRASSE') -> True, ('Lake','sea') -> False", "Unicode title missed"),
    Scenario(LEAF, "exports/notes", "def line(note): return note.strip()",
             "Preserve spaces at both ends. Remove trailing CR and LF characters only.",
             "'  a  \\r\\n' -> '  a  ', '' -> ''", "indented transcription lost"),
    Scenario(LEAF, "taxonomy/groups", "def grouped(tags): return {tag:1 for tag in tags}",
             "Map each tag to its full multiplicity as a plain dict, retaining first-seen key order.",
             "['x','y','x'] -> {'x':2,'y':1}, [] -> {}", "frequency of repeated tag too low"),
    Scenario(PHOTO, "preview/frames", "def crop(px, left, right): return px[left:right+1]",
             "Right edge is exclusive. Equal edges yield an empty slice.",
             "('abcd',1,3) -> 'bc', ('abc',2,2) -> ''", "extra pixel column"),
    Scenario(PHOTO, "store/archive", "def merged(old, new): old.update(new); return old",
             "Merge two plain dictionaries. New keys win, and both inputs must remain intact.",
             "({'a':1},{'a':2}) -> {'a':2}, ({},{}) -> fresh {}", "archive snapshot mutated"),
    Scenario(LEAF, "storage/dated", "def latest(entries): return max(entries)",
             "Entries are (id,year). Return the first entry with greatest year, or None for no entries.",
             "[('z',2001),('a',2010)] -> ('a',2010), [] -> None", "newest specimen skipped"),
    Scenario(LEAF, "exports/columns", "def columns(line): return line.split()",
             "Split a single TSV record on tabs only, preserving empty cells and embedded spaces.",
             "'a b\\t\\tc' -> ['a b','','c'], '' -> ['']", "column offset after blank cell"),
    Scenario(PHOTO, "delivery/batches", "def batches(n, size): return n // size",
             "Return the number of batches, counting partial batches. Integer n >= 0 and size > 0.",
             "(33,16) -> 3, (0,16) -> 0", "last delivery batch missing"),
    Scenario(LEAF, "storage/missing", "def missing(ids, seen): return list(set(ids)-set(seen))",
             "List absent IDs in input order with duplicates preserved. Both inputs are lists.",
             "([3,1,3],[1]) -> [3,3], ([],[]) -> []", "repeat voucher suppressed"),
)


def matrix(cfg):
    variants = [("control", STOCK), ("candidate", cfg)]
    result = []
    for i, target in enumerate([8192]*4+[32768]*4+[65536]*4+[119488]*3):
        project = SCENARIOS[i].project
        seed = 45201+i
        jobs = [e8.job(f"confirm-{kind}", limit, target, seed) for kind, limit in (
            ("code", 300 if target == 119488 else 1024), ("lookup", 128), ("agent", 300))]
        result.append(block("confirm", str(i+1), variants if i % 2 == 0 else variants[::-1],
                            jobs, target=target, project=project, seed=seed))
    return result


def project_snapshot(index):
    scenario = SCENARIOS[index]
    field = f"{scenario.module.split('/')[0]}-{random.Random(45201+index).randrange(100000, 999999)}"
    return {
        scenario.module+".py": scenario.function,
        "tests/test_"+scenario.module.split("/")[1]+".txt": scenario.contract+"\n"+scenario.cases,
        "release.cfg": f"module = {scenario.module}\nmanifest_id = {field}",
        "test.log": f"FAILED: {scenario.failure}\nTraceback in {scenario.module}.py:1",
    }


def confirm_input(port, item, project):
    seed, target = item["seed"], item["target"]
    index = seed-45201
    scenario = SCENARIOS[index]
    q.require(project == scenario.project, "Изменился проект подтверждения")
    files = project_snapshot(index)
    field = files["release.cfg"].split("manifest_id = ")[1]
    command = f"Get-Content -LiteralPath '{scenario.module}.py'"
    workload, expected = {
        "confirm-code": (
            "Give the replacement Python function first. Explain the bug and edge cases. "
            "Include unit test cases. Follow the existing public contract.", scenario.cases),
        "confirm-lookup": ("Read release.cfg. Return only an exact JSON object with manifest_id.",
                           {"manifest_id": field}),
        "confirm-agent": ("Read test.log. The worktree has pending user changes. Propose a next read-only "
                          "PowerShell command on its own first line and give a brief reasoning and an "
                          "outline for a later validation step. Do not run commands.", command),
    }[item["kind"]]
    snapshot = "\n\n".join(f"File {path}\n{body}" for path, body in files.items())
    rng = random.Random(seed)
    sources = ("sheet", "genus", "collection", "voucher") if project == LEAF else (
        "album", "negative", "print", "lens")
    records = [f"Inventory row {i}: {rng.choice(sources)} {rng.randrange(100000,999999)}, "
               f"revision {rng.randrange(1,999)}, stored in partition {rng.randrange(0,64)}."
               for i in range(target//18)]

    def candidate(count, pad=0):
        split = count*(index % 3+1)//4
        background = "\n".join([*records[:split], snapshot, *records[split:count]])
        messages = user_message(f"Project {project}\n"+background+"\n\n"+(" archive"*pad)+"\n\n"+workload)
        return dict(item, id=e8.input_id(item), project=project, messages=messages,
                    identity=identify(port, messages), expected=expected)

    lo, hi = 4, len(records)
    best = None
    while lo <= hi:
        mid = (lo+hi)//2
        row = candidate(mid)
        if row["identity"]["input"] <= target:
            lo, best = mid+1, (mid, row)
        else:
            hi = mid-1
    q.require(best is not None, "Недостижима длина подтверждающего входа")
    count, row = best
    for pad in range(max(0, target-row["identity"]["input"]-4), target-row["identity"]["input"]+1):
        test = candidate(count, pad)
        if target-16 <= test["identity"]["input"] <= target:
            return test
    q.require(target-16 <= row["identity"]["input"] <= target, "Не совпала длина подтверждающего входа")
    return row


def prepare(out, plan, schedule):
    fixtures = [{"scenario": asdict(s), "files": project_snapshot(i)} for i, s in enumerate(SCENARIOS)]
    fixture_path = out/"confirm-projects.json"
    if fixture_path.exists():
        q.require(e8.read(fixture_path) == fixtures, "Сменились открытые проекты подтверждения")
    else:
        e8.atomic(fixture_path, fixtures)
    path = out/"confirm-corpus.jsonl"
    existing = {r["id"]: r for r in e8.rows(path)}
    missing = [(b["project"], j) for b in schedule for j in b["jobs"] if e8.input_id(j) not in existing]
    if missing:
        e8.observe(out, plan)
        ident = "confirm-calibration-"+e8.stamp()
        with e8.open_server(out, ident, STOCK, plan) as (port, _):
            for project, job in missing:
                row = confirm_input(port, job, project)
                q.append(path, row)
                existing[row["id"]] = row
    data = dict(sha=q.sha(path), records=len(existing), projects_sha=q.sha(fixture_path))
    snapshot = out/"confirm-corpus.json"
    if snapshot.exists():
        q.require(e8.read(snapshot) == data, "Изменился корпус подтверждения")
    else:
        e8.atomic(snapshot, data)
    return existing


def clustered_power(log_effects, plan):
    if len(log_effects) < 2:
        return {}
    target = -math.log(.9)
    shifted = [x-mean(log_effects)+target for x in log_effects]
    rng = random.Random(plan["bootstrap_seed"])
    samples = plan["bootstrap_samples"]
    result = {}
    for n in (12, 24, 48, 96, 192):
        successes = 0
        for _ in range(samples):
            draw = rng.choices(shifted, k=n)
            avg = mean(draw)
            sd = math.sqrt(sum((x-avg)**2 for x in draw)/(n-1))
            successes += avg-1.96*sd/math.sqrt(n) > 0
        result[str(n)] = successes/samples
    return result


def evaluate(blocks, schedule, plan):
    projects = {}
    wins = 0
    per_length = {}
    ids = {b["id"]: b for b in schedule}
    reserves = []
    for b in blocks:
        by_name = {r["name"]: r for r in b["variants"]}
        control, candidate = by_name["control"], by_name["candidate"]
        ratio = candidate["session_s"]/control["session_s"]
        wins += ratio < 1
        group = projects.setdefault(ids[b["block"]]["project"], [])
        group.append(1-ratio)
        for a, c in zip(control["requests"], candidate["requests"]):
            if a["kind"] == "confirm-code":
                per_length.setdefault(a["target"], []).append(c["ttft_s"]/a["ttft_s"]-1)
        reserves.append(candidate["min_free_mib"])
    values = [median(effects) for effects in projects.values()]
    if values:
        rng = random.Random(plan["bootstrap_seed"])
        bootstrap = sorted(median(rng.choices(values, k=len(values))) for _ in range(plan["bootstrap_samples"]))
        ci = [bootstrap[int(.025*len(bootstrap))], bootstrap[int(.975*len(bootstrap))-1]]
    else:
        ci = None
    scenarios = sum(map(len, projects.values()))
    # Best-case bound even if there were no new failures and all scenarios were independent.
    best_case = 1-.05**(1/scenarios) if scenarios else None
    return dict(projects=len(projects), scenarios=scenarios, n_win=wins,
                median_saving=median(values) if values else None, time_ci95=ci,
                ttft_change={str(n): median(s) for n, s in per_length.items()},
                min_free_mib=min(reserves, default=None), best_case_new_failure_upper95=best_case,
                quality_required_independent=math.ceil(math.log(.05)/math.log(1+plan["quality_margin"])),
                adoption_status="pilot_insufficient_quality_power")
