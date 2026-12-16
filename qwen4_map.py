"""E3 frequency maps from verified R1 traces or portable window counts."""
import argparse
import base64
import csv
import gzip
import json
import math
import random
import struct
from array import array
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import qwen4_corpus as corpus
import qwen4_e3 as e3
import qwen4_pilot as p
import qwen4_pilot_report as audit
from qwen4_expert_cache import require, sha, save
from qwen4_screen import screen, SIZE

WINDOWS = ((1,8),(9,32),(33,64),(65,128),(129,159))
CLASSES = p.PLAN["classes"]
QUOTAS = (8,16,32,48,64)


@contextmanager
def csv_out(path, header):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header.split())
        yield writer


def count_windows(records):
    require(len(records)%40 == 0 and 0 < len(records) <= 159*40, "Длина декода")
    result = []
    for first,last in WINDOWS:
        counts = bytearray(SIZE)
        for layer, ids in records[(first-1)*40:last*40]:
            offset = 256*layer
            for expert in ids:
                counts[offset+expert] += 1
        result.append(bytes(counts))
    return result


def nsteps(row, phase):
    if phase is None:
        return row["steps"]
    first,last = WINDOWS[phase]
    return max(0,min(row["steps"],last)-first+1)


def check_windows(row):
    require(1 <= row["steps"] <= 159 and len(row["counts"]) == len(WINDOWS), "Нет окон")
    for i,values in enumerate(row["counts"]):
        n = nsteps(row,i)
        require(len(values) == SIZE and max(values) <= n and
                all(sum(values[j:j+256]) == 8*n for j in range(0,SIZE,256)), "Нарушение top-8")
    row["full"] = bytes(map(sum, zip(*row["counts"])))


def collect(run, dest, expected=300):
    manifest = p.read_json(run/"manifest.json")
    for name, checksum in manifest["hashes"].items():
        path = run/"preflight.json" if name == "preflight" else run/"sources"/name
        require(sha(path) == checksum, f"Снимок изменён {name}")
    require(sha(run/"corpus.jsonl") == manifest["corpus_sha256"], "Контрольная сумма корпуса")
    jobs = p.rows(run/"corpus.jsonl")
    rows = p.rows(run/"validated.jsonl")
    accepted = {r["load_id"] for r in p.rows(run/"attempts.jsonl") if r["state"]=="accepted"}
    require(len(jobs) == len(rows) == expected, f"Требуются все {expected} попыток")
    empty = e3.verify_controls(run)
    temp = dest/"windows.tmp"
    with gzip.open(temp,"wt",encoding="utf8",compresslevel=4) as f:
        for i,(row,job) in enumerate(zip(rows,jobs),1):
            require(row["load_id"] in accepted and row["load_id"].split("-retry")[0] == e3.ident(i,job)
                    and row["prompt_sha256"] == job["prompt_sha256"]
                    and row["rendered_sha256"] == job["rendered_sha256"]
                    and row["input"] == job["input_tokens"] and row["family_id"] == job["family_id"]
                    and row["variant_id"] == job["variant_id"], "Задача не соответствует корпусу")
            records = audit.check_attempt(run,row,empty,True)
            portable = {k:row[k] for k in ("load_id","family_id","variant_id","prompt_sha256","routing_sha256",
                        "input","output","finish","steps","untraced_tokens","wall_s","load_s","decode_s",
                        "prefill_s","trace_bytes","events_bytes","peak_mib","min_ram_mib")}
            portable["category"] = job["category"]
            portable["counts"] = [base64.b64encode(v).decode("ascii") for v in count_windows(records)]
            print(json.dumps(portable,separators=(",",":")),file=f)
            if i%50 == 0 or i == expected:
                p.q.say(f"Verified {i}/{expected}")
    temp.replace(dest/"windows.jsonl.gz")
    log = [r for r in p.rows(run/"attempts.jsonl") if r["family_id"] != "control"]
    elapsed = (datetime.fromisoformat(log[-1]["utc"])-datetime.fromisoformat(log[0]["utc"])).total_seconds()
    save(dest/"evidence.json",dict(run=run.name,plan=manifest["plan"]["target"]["revision"],
         screening=manifest["screening"],hashes=manifest["hashes"],elapsed_s=elapsed,
         failures=len(p.rows(run/"errors.jsonl")),disk_bytes=p.disk_bytes(run),
         windows_sha256=sha(dest/"windows.jsonl.gz"),verified_events=True))


def read_counts(source, jobs=None):
    evidence = p.read_json(source/"evidence.json")
    require(evidence["windows_sha256"] == sha(source/"windows.jsonl.gz"), "Изменены частоты окон")
    with gzip.open(source/"windows.jsonl.gz","rt",encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    if jobs is None:
        jobs = corpus.corpus()
    require(len(rows) == len(jobs) and jobs, "Размер карты")
    for row,job in zip(rows,jobs):
        require(all(row[k] == job[k] for k in ("prompt_sha256","category","family_id","variant_id"))
                and row["steps"] == row["output"]-1, "Неверная задача или число шагов")
        row["counts"] = [base64.b64decode(c,validate=True) for c in row["counts"]]
        check_windows(row)
    return rows


def grouped(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["family_id"]].append(row)
    return result


def family_rates(items, phase):
    active = [(r["full"] if phase is None else r["counts"][phase], nsteps(r,phase)) for r in items
              if nsteps(r,phase)]
    if not active:
        return None
    values = array("d",[0.])*SIZE
    for counts,n in active:
        scale = 1/(n*len(active))
        for j,v in enumerate(counts):
            if v:
                values[j] += v*scale
    return values


def avg(vectors):
    return array("d",(math.fsum(col)/len(vectors) for col in zip(*vectors)))


def fmt(value):
    return "" if value is None else f"{value:.9g}"


def class_maps(rows,dest):
    by_family = grouped(rows)
    reach = {}
    full = {}
    with csv_out(dest/"expert_task_map.csv.gz",
                 "category phase layer expert families scenarios T C p q weighted_p prevalence_families") as w:
        for phase in [None,*range(len(WINDOWS))]:
            label = "all" if phase is None else "%d-%d"%WINDOWS[phase]
            reach[label] = {}
            for cat in CLASSES:
                subset = [r for r in rows if r["category"] == cat and nsteps(r,phase)]
                t = sum(nsteps(r,phase) for r in subset)
                values = {family:family_rates(items,phase) for family,items in by_family.items()
                          if items[0]["category"] == cat}
                valid = {k:v for k,v in values.items() if v is not None}
                reach[label][cat] = dict(families=len(valid),scenarios=len(subset),steps=t)
                if phase is None:
                    full[cat] = valid
                freq = avg(list(valid.values())) if valid else None
                counts = list(map(sum,zip(*(r["full"] if phase is None else r["counts"][phase] for r in subset))))
                for j in range(SIZE):
                    prefix = [cat,label,j//256,j%256,len(valid),len(subset),t]
                    if not valid:
                        w.writerow(prefix+[""]*5)
                        continue
                    hits = sum(v[j]>0 for v in valid.values())
                    w.writerow(prefix+[counts[j],fmt(freq[j]),fmt(freq[j]/8),fmt(counts[j]/t),hits])
                if valid:
                    require(all(math.isclose(sum(freq[j:j+256]),8) for j in range(0,SIZE,256)), "Сумма p")
    return full,reach


def prefix_stats(rows, k):
    eligible = [row for row in rows if row["variant_id"] == "base" and row["steps"] >= k]
    totals = [0]*SIZE
    end = next(i for i,w in enumerate(WINDOWS) if w[1]==k)
    for r in eligible:
        for j,values in enumerate(zip(*r["counts"][:end+1])):
            totals[j] += any(values)
    return len(eligible),totals


def inventory(rows, full, dest, pv, bh, by):
    prefixes = [prefix_stats(rows,k) for k in (8,32,64)]
    totals = list(map(sum,zip(*(r["full"] for r in rows))))
    steps = sum(r["steps"] for r in rows)
    vectors = [v for group in full.values() for v in group.values()]
    overall = avg(vectors)
    states = Counter()
    with csv_out(dest/"expert_inventory.csv",
                 "layer owner expert status C T families categories p q weighted_p n8 seen8 n32 seen32 n64 seen64 perm_p bh_q by_q") as w:
        for j in range(SIZE):
            hits = sum(v[j]>0 for v in vectors)
            ncat = sum(any(v[j]>0 for v in cat.values()) for cat in full.values())
            status = "unseen" if hits == 0 else "sparse" if hits < 6 else "observed"
            states[status] += 1
            fields = [value for n,t in prefixes for value in (n,t[j])]
            w.writerow([j//256,j//256,j%256,status,totals[j],steps,hits,ncat,
                        fmt(overall[j]),fmt(overall[j]/8),fmt(totals[j]/steps),*fields,
                        fmt(pv[j]),fmt(bh[j]),fmt(by[j])])
    return states


def ranking(scores, start, ties=None):
    keys = range(start,start+256)
    if ties is None:
        return sorted(keys,key=lambda j:-round(scores[j],12))
    return sorted(keys,key=lambda j:(-round(scores[j],12),ties[j]))


def transfer(full, dest):
    stable = {}
    scores = defaultdict(list)
    rng = random.Random(20261215)
    ties = [rng.random() for _ in range(SIZE)]
    all_vectors = {k:v for group in full.values() for k,v in group.items()}
    pooled = list(map(math.fsum,zip(*all_vectors.values())))
    with csv_out(dest/"transfer.csv", "category family profile quota coverage randomized_ties") as w:
        for cat, group in full.items():
            own = list(map(math.fsum,zip(*group.values())))
            stability = [0]*SIZE
            for name,test in group.items():
                for profile,totals in (("class",own),("global",pooled)):
                    weights = [a-b for a,b in zip(totals,test)]
                    coverage = Counter()
                    randomized = Counter()
                    for start in range(0,SIZE,256):
                        order = ranking(weights,start)
                        shuffled = ranking(weights,start,ties)
                        if profile == "class":
                            for j in order[:64]:
                                stability[j] += 1
                        for k in QUOTAS:
                            coverage[k] += sum(test[j] for j in order[:k])/320
                            randomized[k] += sum(test[j] for j in shuffled[:k])/320
                    for k in QUOTAS:
                        w.writerow([cat,name,profile,k,fmt(coverage[k]),fmt(randomized[k])])
                        scores[profile,k].append(coverage[k])
            stable[cat] = stability
    return stable,{profile:{k:mean(scores[profile,k]) for k in QUOTAS} for profile in ("global","class")}


def candidates(rows, full, stable, matched, dest):
    result = []
    counts = Counter()
    for cat,group in full.items():
        vectors = list(group.values())
        background = avg([v for c,g in full.items() if c != cat for v in g.values()])
        contrasts = {}
        cases = grouped([r for r in rows if r["category"] == cat])
        for variant in ("format","operation"):
            diffs = []
            for items in cases.values():
                pair = {r["variant_id"]:r for r in items}
                if variant in pair:
                    base,target = pair["base"],pair[variant]
                    diffs.append(array("d",(x/target["steps"]-y/base["steps"]
                                          for x,y in zip(target["full"],base["full"]))))
            contrasts[variant] = avg(diffs)
        for j,col in enumerate(zip(*vectors)):
            n = sum(x>0 for x in col)
            if n < 6:
                continue
            target = math.fsum(col)/len(col)
            diff = target-background[j]
            minimum = (math.fsum(col)-max(col))/(len(col)-1)-background[j]
            if diff < .05 or minimum <= 0:
                continue
            counts[cat] += 1
            result.append([cat,j//256,j%256,n,target,background[j],diff,minimum,
                           median(col),min(col),max(col),stable[cat][j],
                           matched[cat][j] if cat in matched else None,
                           contrasts["format"][j],contrasts["operation"][j]])
    result.sort(key=lambda r:(r[0],-r[6],r[1],r[2]))
    with csv_out(dest/"candidates.csv",
                 "category layer expert families p background delta min_delta_loo median min max top64_folds matched_delta_8 format_delta operation_delta") as w:
        for row in result:
            w.writerow(row[:4]+[fmt(v) for v in row[4:]])
    return counts


def heatmap(dest, reach):
    phases = list(reach)
    data = bytearray(len(phases)*len(CLASSES)*SIZE*2)
    with gzip.open(dest/"expert_task_map.csv.gz", "rt", encoding="utf8") as f:
        reader = csv.DictReader(f)
        count = 0
        for row in reader:
            pos = (phases.index(row["phase"])*len(CLASSES)+CLASSES.index(row["category"]))*SIZE
            pos += int(row["layer"])*256+int(row["expert"])
            require(pos == count, "Порядок ячеек карты")
            value = round(10000*float(row["p"])) if row["p"] else 65535
            struct.pack_into("<H",data,2*pos,value)
            count += 1
    require(2*count == len(data), "Неполная карта")
    dataset = dict(categories=CLASSES, phases=phases, reach=reach, encoded=base64.b64encode(data).decode())
    template = (p.STUDY/"map.html.in").read_text(encoding="utf8")
    require(template.count("__DATA__") == 1, "В шаблоне карты должен быть один маркер данных")
    (dest/"map.html").write_text(template.replace("__DATA__",json.dumps(dataset)),encoding="utf8")


def analyze(source,dest):
    rows = read_counts(source)
    full,reach = class_maps(rows,dest)
    heatmap(dest,reach)
    metadata,matched,pv,bh,by = screen(rows)
    states = inventory(rows,full,dest,pv,bh,by)
    stable,coverage = transfer(full,dest)
    shortlist = candidates(rows,full,stable,matched,dest)
    result = dict(steps=sum(r["steps"] for r in rows), responses=Counter(r["finish"] for r in rows),
                  phases=reach, inventory=states, screen=metadata, coverage=coverage, candidates=shortlist,
                  stats={k:audit.describe([r[k] for r in rows]) for k in ("input","output","wall_s","load_s",
                         "prefill_s","decode_s","trace_bytes","events_bytes")})
    save(dest/"map.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("phases","stats")},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run",type=Path)
    mode.add_argument("--counts",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.run:
        collect(args.run,args.out)
    analyze(args.counts or args.out,args.out)
