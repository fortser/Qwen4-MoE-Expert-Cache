"""Exploratory blocked permutation screen for E3. Standard library only."""
from collections import defaultdict
import math
import random

from qwen4_expert_cache import require

SIZE = 40*256
GROUPS = (("PY-GEN","PY-FIX","CPP"), ("REVIEW","AGENT","LOG","EN","MATH"))


def adjust(pvalues, dependent=False):
    n = len(pvalues)
    factor = n * (math.fsum(1/i for i in range(1, n+1)) if dependent else 1)
    order = sorted(range(n), key=pvalues.__getitem__)
    running = 1.
    result = [0.]*n
    for rank in range(n, 0, -1):
        i = order[rank-1]
        running = min(running, pvalues[i]*factor/rank)
        result[i] = running
    return result


def blocks_for(rows):
    base = {(r["category"],r["family_id"][-2:]):r for r in rows if r["variant_id"] == "base"}
    blocks = []
    for group in GROUPS:
        for i in range(1,19):
            cases = [base[category,f"{i:02}"] for category in group]
            if any(r["steps"] < 8 for r in cases):
                continue
            bands = defaultdict(list)
            for row in cases:
                key = 2 if row["input"] >= 1024 else int(row["input"] >= 160)
                bands[key].append(row)
            blocks.extend(bands.values())
    return blocks


def score(totals):
    # Each integer packs a vector of counts in base 256. Each component is
    # at most 18 families * 8 steps = 144. No carry into the neighbouring ID.
    vectors = [v.to_bytes(SIZE, "little") for v in totals]
    return [sum(n*n for n in counts) for counts in zip(*vectors)]


def screen(rows, permutations=9999, seed=20261215):
    rng = random.Random(seed)
    groups = blocks_for(rows)
    categories = sum(GROUPS, ())
    fixed = [0]*len(categories)
    exchange = []
    differences = defaultdict(list)
    for block in groups:
        indices = [categories.index(r["category"]) for r in block]
        vectors = [r["counts"][0] for r in block]
        require(all(len(v) == SIZE and max(v) <= 8 for v in vectors), "Некорректное окно 1–8")
        packed = [int.from_bytes(v, "little") for v in vectors]
        if len(block) == 1:
            fixed[indices[0]] += packed[0]
            continue
        exchange.append((indices, packed))
        for j, row in enumerate(block):
            peers = vectors[:j]+vectors[j+1:]
            diff = [(a-sum(b)/len(b))/8 for a,*b in zip(vectors[j],*peers)]
            differences[row["category"]].append(diff)
    require(exchange, "Нет сопоставимых блоков")

    def totals(shuffle):
        result = fixed.copy()
        for indices, values in exchange:
            if shuffle:
                rng.shuffle(values)
            for i,value in zip(indices,values):
                result[i] += value
        return result

    observed = score(totals(False))
    exceed = [0]*SIZE
    for _ in range(permutations):
        trial = score(totals(True))
        for i,(a,b) in enumerate(zip(trial,observed)):
            exceed[i] += a >= b
    pv = [(1+c)/(1+permutations) for c in exceed]
    bh = adjust(pv)
    by = adjust(pv, True)
    matched = {cat:[math.fsum(col)/len(items) for col in zip(*items)] for cat,items in differences.items()}
    metadata = dict(seed=seed, permutations=permutations, matched_n={k:len(v) for k,v in differences.items()},
                    exchangeable_blocks=len(exchange), fixed=sum(len(b)==1 for b in groups),
                    bh05=sum(x<=.05 for x in bh), by05=sum(x<=.05 for x in by))
    return metadata, matched, pv, bh, by
