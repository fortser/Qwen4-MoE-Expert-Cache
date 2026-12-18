"""Frozen selection matrices and scoring for E8 cache, ubatch and MTP."""
from dataclasses import replace
from statistics import median

from qwen4_e8 import Config, job
import qwen4_expert_cache as q


STOCK = Config(5120)


def block(stage, suffix, variants, jobs, **attrs):
    return dict(stage=stage, id=f"{stage}-{suffix}", jobs=jobs, **attrs,
                variants=[dict(name=name, config=vars(cfg), argv=cfg.argv(q.MODEL, "<port>"))
                          for name, cfg in variants])


def cache_jobs(target, seed):
    return [job("code", 300, target, seed, True), job("lookup", 128, target, seed),
            job("agent", 320 if target == 119488 else 384, target, seed)]


def cache_matrix(plan):
    configs = {"5120": STOCK, "4096": replace(STOCK, cache=4096),
               "Auto": Config("auto", manual=False, mode="mmap+mlock")}
    orders = [("5120", "4096", "Auto"), ("4096", "Auto", "5120"), ("Auto", "5120", "4096")]
    return [block("cache", f"{target}-r{i}", [(k, configs[k]) for k in order],
                  cache_jobs(target, seed), target=target, round=i)
            for target in (8192, 65536)
            for i, (seed, order) in enumerate(zip(plan["corpus_seeds"], orders), 1)]


def cache_boundary(plan, alternate):
    return boundary("cache", plan, STOCK, alternate, cache_jobs)


def ubatch_matrix(plan, cfg):
    configs = {n: replace(cfg, ub=n) for n in (512, 1024, 2048)}
    orders = [(512, 1024, 2048), (1024, 2048, 512), (2048, 512, 1024)]
    return [block("ubatch", f"{target}-r{i}", [(str(n), configs[n]) for n in order],
                  [job("code", 300, target, seed, True)], target=target, round=i)
            for target in (8192, 65536)
            for i, (seed, order) in enumerate(zip(plan["corpus_seeds"], orders), 1)]


def boundary(stage, plan, baseline, alternate, jobs):
    modes = [("control", baseline), ("alternate", alternate)]
    return [block(stage, f"boundary-r{i}", modes if i % 2 else modes[::-1],
                  jobs(119488, seed), target=119488, round=i)
            for i, seed in enumerate(plan["corpus_seeds"], 1)]


def mtp_probe(plan, cfg):
    return [block("mtp", f"probe-{d}", [(str(d), replace(cfg, depth=d))],
                  [job("copy", 256, 8192, plan["corpus_seeds"][0], True)], target=8192)
            for d in range(5)]


def mtp_matrix(plan, cfg, admitted):
    orders = [(0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (2, 4, 0, 1, 3)]
    return [block("mtp", f"select-r{i}", [(str(d), replace(cfg, depth=d)) for d in order if d in admitted],
                  [job("code", 300, 8192, seed, True), job("copy", 768, 8192, seed, True),
                   job("agent", 384, 8192, seed)], target=8192, round=i)
            for i, (seed, order) in enumerate(zip(plan["corpus_seeds"], orders), 1)]


def mtp_output_lengths(plan, cfg, depths):
    modes = [0, *sorted(set(depths)-{0})]
    return [block("mtp", f"length-r{i}", [(str(d), replace(cfg, depth=d)) for d in order],
                  [job(k, n, 16384, seed, True) for k in ("code", "copy") for n in (256, 768)],
                  target=16384, round=i)
            for i, seed in enumerate(plan["corpus_seeds"], 1)
            for order in [modes[(i-1) % len(modes):]+modes[:(i-1) % len(modes)]]]


def mtp_transfer(plan, cfg, depth):
    modes = [("0", cfg), (str(depth), replace(cfg, depth=depth))]
    return [block("mtp", f"transfer-{target}-r{i}", modes if i % 2 else modes[::-1],
                  [job("code", 300, target, seed, True),
                   job("agent", 320-depth if target == 119488 else 384, target, seed)],
                  target=target, round=i)
            for target in (65536, 119488)
            for i, seed in enumerate(plan["corpus_seeds"], 1)]


def select(blocks, control, candidates, plan, metric, required_targets):
    rows = []
    for name in candidates:
        by_target = {n: [] for n in required_targets}
        reserves = []
        for b in blocks:
            variants = {r["name"]: r for r in b["variants"]}
            if control not in variants or name not in variants:
                continue
            a, other = variants[control], variants[name]
            target = a["requests"][0]["target"]
            if (target not in by_target or not a["fixed_length"] or not other["fixed_length"]
                    or not other["memory_admitted"]):
                continue
            reserves.append(other["min_free_mib"])
            by_target[target].append(1-metric(other)/metric(a))
        complete = all(len(pairs) == 3 for pairs in by_target.values())
        wins = {n: sum(s > 0 for s in pairs) for n, pairs in by_target.items()}
        saving = (sum(median(pairs) for pairs in by_target.values())/len(by_target)) if complete else None
        rows.append(dict(name=name, pairs={str(n): v for n, v in by_target.items()},
                         wins={str(n): v for n, v in wins.items()}, saving=saving, complete=complete,
                         min_free_mib=min(reserves, default=0),
                         advances=complete and saving >= plan["selection_saving"]
                         and all(n >= 2 for n in wins.values())))
    complete = [r for r in rows if r["complete"]]
    complete.sort(key=lambda r: r["saving"], reverse=True)
    advances = [r for r in complete if r["advances"]]
    return dict(results=rows, best=complete[0]["name"] if complete else control,
                selected=advances[0]["name"] if advances else control)


def total_queries(variant, kinds=None):
    return sum(r["total_s"] for r in variant["requests"] if kinds is None or r["kind"] in kinds)
