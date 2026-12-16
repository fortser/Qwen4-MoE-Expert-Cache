"""Frozen E4 candidates. All rankings use the E3 split only."""
import random
from collections import Counter
from pathlib import Path

import qwen4_map as m
import qwen4_pilot as pilot
from qwen4_expert_cache import require, save, sha, write_ids
from qwen4_specialization import ROOT, verify_code0


TRAIN = ROOT/"report-data/e3"
POLICIES = ("PG", "PD", "PM25", "PM50", "PM75", "early32")
SEEDS = (20261215, 20261216, 20261217)
QUOTA = 64


def class_rates(rows):
    classes = {}
    for category in m.CLASSES:
        grouped = m.grouped([r for r in rows if r["category"] == category])
        classes[category] = m.avg([m.family_rates(items, None) for items in grouped.values()])
    return classes


def mix(common, domain, n):
    # Both lists contain indices of the same layer in descending rank order.
    return list(dict.fromkeys(common[:n] + domain))[:QUOTA]


def validate_profile(indices):
    require(len(indices) == len(set(indices)) == 40*QUOTA
            and Counter(i//256 for i in indices) == {layer:QUOTA for layer in range(40)},
            "Нарушена квота или повтор ID")


def build(dest):
    verify_code0()
    rows = m.read_counts(TRAIN)
    rates = class_rates(rows)
    common = m.avg(list(rates.values()))
    profiles = {}
    denominators = {}
    with m.csv_out(dest/"rankings.csv.gz", "category layer rank global_id domain_id early_id") as writer:
        for category, scores in rates.items():
            base = [r for r in rows if r["category"] == category]
            denominators[category], support = m.prefix_stats(base, 32)
            require(denominators[category], "Нет полного окна 1–32")
            candidates = {label:[] for label in POLICIES}
            for layer in range(40):
                global_ids = m.ranking(common, layer*256)
                domain = m.ranking(scores, layer*256)
                early = sorted(domain, key=lambda j:-support[j])
                for rank, (g,d,e) in enumerate(zip(global_ids,domain,early),1):
                    writer.writerow([category,layer,rank,g%256,d%256,e%256])
                for label,n in zip(POLICIES[:5], (64,0,16,32,48)):
                    candidates[label].extend(mix(global_ids,domain,n))
                candidates["early32"].extend(early[:QUOTA])
            for seed in SEEDS:
                rng = random.Random(seed)
                candidates[f"PR{seed}"] = [256*layer+e for layer in range(40)
                                           for e in rng.sample(range(256),QUOTA)]
            profiles[category] = candidates
    return profiles, denominators


def export(dest, profiles, denominators):
    folder = dest/"profiles"
    folder.mkdir(exist_ok=True)
    unique = {}
    labels = {}
    for category, candidates in profiles.items():
        labels[category] = {}
        for label,indices in candidates.items():
            validate_profile(indices)
            key = tuple(sorted(indices))
            if key not in unique:
                name = label if label == "PG" or label.startswith("PR") else f"{category}_{label}"
                path,checksum,_ = write_ids(folder,name,[divmod(i,256) for i in key])
                unique[key] = dict(file=path.name,sha256=checksum)
            labels[category][label] = unique[key]
    geometry = pilot.PLAN["code0"]
    sizes = geometry["expert_bytes"]
    metadata = dict(training_windows_sha256=sha(TRAIN/"windows.jsonl.gz"),
                    script_sha256=sha(Path(__file__)),cache_mib=5120,
                    slots=geometry["device_slots"],bytes_per_expert=sizes,
                    bytes_per_profile=sum(n*s*QUOTA for n,s in zip((16,8,16),sizes)),
                    pairs=40*QUOTA, quota=QUOTA, early_denominators=denominators,
                    random_seeds=SEEDS, distinct=len(unique), profiles=labels)
    save(folder/"index.json", metadata)
    return metadata
