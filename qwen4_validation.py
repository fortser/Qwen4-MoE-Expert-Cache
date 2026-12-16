"""Validate E3 rankings on E4. Replay from portable windows or verify all events."""
import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import qwen4_map as m
import qwen4_profiles as profiles
from qwen4_e4 import validation_jobs
from qwen4_expert_cache import require, save, sha
from qwen4_screen import GROUPS
from qwen4_specialization import STUDY, read_json

SEED = 20261215


def coverage(counts, steps, indices):
    return sum(counts[j] for j in indices)/(320*steps)


def prefixes(row):
    yield "full", row["steps"], row["full"]
    for i,n in enumerate((8,32,64)):
        if row["steps"] >= n:
            yield str(n), n, list(map(sum, zip(*row["counts"][:i+1])))


def summarize(gains):
    return dict(n=len(gains), mean=mean(gains), wins=sum(g>0 for g in gains),
                ties=sum(g==0 for g in gains), minimum=min(gains), maximum=max(gains))


def bootstrap(groups, repetitions=10000):
    rng = random.Random(SEED)
    count = sum(map(len,groups))
    samples = sorted(math.fsum(rng.choice(g) for g in groups for _ in g)/count
                     for _ in range(repetitions))
    return [samples[int(.025*repetitions)], samples[math.ceil(.975*repetitions)-1]]


def permutation(matrix, labels, repetitions=9999):
    rng = random.Random(SEED)
    order = labels.copy()

    def total():
        return math.fsum(row[label] for row,label in zip(matrix,order))

    observed = total()
    null = []
    for _ in range(repetitions):
        rng.shuffle(order)
        null.append(total())
    return dict(seed=SEED, permutations=repetitions, observed=observed/len(labels),
                shuffled=mean(null)/len(labels), p=(1+sum(x>=observed for x in null))/(1+len(null)))


def choose(scores):
    # max retains the first label on a tie. Controls cannot win the selection.
    return max(profiles.POLICIES, key=scores.__getitem__)


def evaluate(rows, lists, dest):
    by_class = defaultdict(list)
    windows = defaultdict(list)
    paired = defaultdict(list)
    matrix, labels = [], []
    names = list(lists[m.CLASSES[0]])
    with m.csv_out(dest/"coverage.csv", "category family variant window steps "+" ".join(names)) as writer:
        for family, items in m.grouped(rows).items():
            cat = items[0]["category"]
            variants = {}
            family_windows = defaultdict(list)
            for r in items:
                for window, steps, counts in prefixes(r):
                    scores = {key:coverage(counts,steps,ids) for key,ids in lists[cat].items()}
                    writer.writerow([cat,family,r["variant_id"],window,steps]+[m.fmt(scores[k]) for k in names])
                    family_windows[window].append(scores["PD"]-scores["PG"])
                    if window == "full":
                        variants[r["variant_id"]] = scores
            for window, values in family_windows.items():
                windows[window].append(mean(values))
            base = variants["base"]
            windows["base"].append(base["PD"]-base["PG"])
            for key, v in variants.items():
                if key != "base":
                    paired[key].append((base["PD"]-base["PG"], v["PD"]-v["PG"]))
            by_class[cat].append({name:mean(s[name] for s in variants.values()) for name in names})
            matrix.append({c:mean(coverage(r["full"],r["steps"],lists[c]["PD"]) for r in items)
                           for c in m.CLASSES})
            labels.append(cat)

    result = {}
    groups = []
    for cat in m.CLASSES:
        families = by_class[cat]
        require(len(families)==6, "Неверное число кластеров")
        gains = [v["PD"]-v["PG"] for v in families]
        groups.append(gains)
        scores = {name:mean(v[name] for v in families) for name in names}
        result[cat] = dict(scores=scores, gain=summarize(gains), ci95=bootstrap([gains]), winner=choose(scores))
    pooled = {name:mean(x["scores"][name] for x in result.values()) for name in names}
    changes = {name:dict(n=len(pairs),base=mean(x for x,y in pairs),variant=mean(y for x,y in pairs),
                         change=mean(y-x for x,y in pairs),positive=sum(y>0 for x,y in pairs))
               for name,pairs in paired.items()}
    # Descriptive sensitivity check: keep broad response types and language fixed.
    peers = {}
    for group in GROUPS:
        subset = [(r,c) for r,c in zip(matrix,labels) if c in group]
        peers[",".join(group)] = permutation([r for r,c in subset],[c for r,c in subset])
    return dict(classes=result, pooled=pooled, paired=changes, sensitivity=peers,
                windows={name:summarize(v) for name,v in windows.items()},
                ci95=bootstrap(groups), bootstrap_repetitions=10000,
                permutation=permutation(matrix, labels))


def replicate(rows, dest):
    rates = profiles.class_rates(rows)
    totals = list(map(math.fsum,zip(*rates.values())))
    stats = defaultdict(Counter)
    distinct = defaultdict(set)
    with (profiles.TRAIN/"candidates.csv").open(encoding="utf8") as source, m.csv_out(
            dest/"replication.csv", "category layer expert delta_e3 p_e4 background_e4 delta_e4") as writer:
        for row in csv.DictReader(source):
            cat = row["category"]
            j = 256*int(row["layer"])+int(row["expert"])
            target = rates[cat][j]
            background = (totals[j]-target)/9
            delta = target-background
            writer.writerow([cat,row["layer"],row["expert"],row["delta"],m.fmt(target),
                             m.fmt(background),m.fmt(delta)])
            for name,passed in (("tested",True), ("positive",delta>0), ("threshold",delta>=.05)):
                if passed:
                    stats[cat][name] += 1
                    stats["total"][name] += 1
                    distinct[name].add(j)
    return dict(by_category=stats, unique_pairs={k:len(v) for k,v in distinct.items()},
                source_sha256=sha(profiles.TRAIN/"candidates.csv"))


def analyze(source, dest):
    evidence = read_json(source/"evidence.json")
    require(evidence["verified_events"] and evidence["plan"] == m.p.TARGET["revision"]
            and evidence["hashes"]["evidence.json"] == sha(profiles.TRAIN/"evidence.json")
            and evidence["hashes"]["e4.md"] == sha(STUDY/"e4.md"), "Сверьте снимок E4 и обучение")
    rows = m.read_counts(source,validation_jobs())
    lists, denominators = profiles.build(dest)
    index = profiles.export(dest,lists,denominators)
    results = evaluate(rows,lists,dest)
    selected = {cat:dict(policy=item["winner"],**index["profiles"][cat][item["winner"]])
                for cat,item in results["classes"].items()}
    save(dest/"selection.json",dict(selected=selected, unknown=index["profiles"]["EN"]["PG"],
         priority=["PY-FIX","AGENT"], primary="selected vs PG", secondary=["P0","PR"],
         profile_index_sha256=sha(dest/"profiles/index.json"), rules_sha256=sha(STUDY/"e4.md"),
         primary_contrasts=m.p.PLAN["primary"], revision=m.p.TARGET["revision"],
         analysis_sha256=sha(Path(__file__)),validation_sha256=evidence["windows_sha256"]))
    steps = sum(r["steps"] for r in rows)
    save(dest/"summary.json",dict(**results, replication=replicate(rows,dest), steps=steps,
         events=steps*320, inputs=sum(r["input"] for r in rows),
         unseen=sum(r["untraced_tokens"] for r in rows), finishes=Counter(r["finish"] for r in rows),
         length_stops=Counter(r["category"] for r in rows if r["finish"]=="length")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run",type=Path)
    src.add_argument("--counts",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.run:
        m.collect(args.run,args.out,expected=80)
    analyze(args.counts or args.out,args.out)
