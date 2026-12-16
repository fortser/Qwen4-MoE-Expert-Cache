"""Scenario planning, not tests of the seven primary contrasts."""
import argparse
import math
import random
from pathlib import Path
from statistics import stdev

import qwen4_map as m
from qwen4_expert_cache import save
from qwen4_profiles import TRAIN

ALPHA = .05/7
GRID = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def sign_p(differences, two_sided):
    """Exact upper tail by subset sums of integral paired differences."""
    observed = sum(differences)
    if two_sided:
        observed = abs(observed)
    weights = [abs(d) for d in differences if d]
    if not weights:
        return 1.
    # Negating a subset of total weight s reduces the all-positive sum by 2s.
    limit = (sum(weights)-observed)//2
    # Each coefficient fits in n+1 bits, so integer shifts implement polynomial multiplication.
    width = len(weights)+1
    mask = (1 << (width*(limit+1)))-1
    counts = 1
    for value in weights:
        counts = (counts + (counts << (width*value))) & mask
    # Sum the coefficients in base 2**width without carrying.
    ways = counts % ((1 << width)-1)
    return min(1., (1+int(two_sided))*ways/(1<<len(weights)))


def equal_effect(two_sided, win=.75):
    for n in range(1,501):
        upper = 0
        power = 0.
        for k in range(n,-1,-1):
            upper += math.comb(n,k)
            if (1+int(two_sided))*upper > ALPHA*2**n:
                break
            power += math.comb(n,k)*win**k*(1-win)**(n-k)
            if two_sided:
                power += math.comb(n,k)*win**(n-k)*(1-win)**k
        if power >= .80:
            return dict(n=n, power=power)


def simulate(noise, width, two_sided, rng, repetitions):
    # Missing pairs stay missing. Randomize the sign of the observed disturbance,
    # then add a 5 pp shift by randomized rounding on the discrete count scale.
    curve = {}
    for n in GRID:
        successes = 0
        for _ in range(repetitions):
            differences = []
            for _ in range(n):
                x = rng.choice(noise)
                if x is not None:
                    shifted = rng.choice((x,-x))+int(.05*width+rng.random())
                    differences.append(min(width,shifted))
            if sum(differences)>0 or two_sided:
                successes += sign_p(differences,two_sided) <= ALPHA
        curve[n] = successes/repetitions
        if curve[n]>=.8:
            return dict(n=n,curve=curve)
    return dict(n=None,curve=curve)


def plan(repetitions=2000):
    rng = random.Random(20261215)
    groups = [items for items in m.grouped(m.read_counts(TRAIN)).values() if len(items)==3]
    results = []
    for contrast in m.p.PLAN["primary"]:
        first,last = contrast["steps"]
        width = last-first+1
        layer,expert = contrast["pair"]
        two = contrast["alternative"]=="two-sided"
        entry = dict(pair=contrast["pair"],min_nonzero=math.ceil(math.log2((1+int(two))/ALPHA)),
                     min_p_six=(1+int(two))/64, equal_magnitude_75=equal_effect(two))
        results.append(entry)
        if "relative_to" in contrast or first==25:
            entry.update(proxy=None,reason="No aligned window in E3 counts")
            continue
        windows = [i for i,(lo,hi) in enumerate(m.WINDOWS) if first<=lo and hi<=last]
        noise = []
        for items in groups:
            pair = [r for r in items if r["variant_id"] in ("base","format")]
            if min(r["steps"] for r in pair)<last:
                noise.append(None)
                continue
            a,b = [sum(r["counts"][i][layer*256+expert] for i in windows) for r in pair]
            noise.append(a-b)
        values = [x/width for x in noise if x is not None]
        entry["proxy"] = dict(eligible=len(values),total=len(noise),nonzero=sum(x!=0 for x in values),
                              sd=stdev(values),**simulate(noise,width,two,rng,repetitions))
    return dict(alpha=ALPHA,seed=20261215,replicates=repetitions,shift=.05,grid=GRID,
                proxy_source="E3 base vs format, symmetrized, missing pairs retained",primary=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    save(args.out, plan())
