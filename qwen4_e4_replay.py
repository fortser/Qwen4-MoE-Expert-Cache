"""Optional E4 diagnostics with the pinned llama.cpp ClassLRU. Never used for selection."""
import argparse
import runpy
from collections import defaultdict
from pathlib import Path

import qwen4_e3 as e3
import qwen4_pilot as p
import qwen4_pilot_report as audit
from qwen4_expert_cache import require, save, sha
from qwen4_specialization import read_json


def simulate(cache_type, layers, capacities, sizes, records, initial=()):
    """Initialize without advancing clocks, then replay only the supplied records."""
    owners = defaultdict(set)
    for group,owner in layers.values():
        owners[group].add(owner)
    caches = {g:cache_type(ids,256,capacities[g]) for g,ids in owners.items()}
    seeds = defaultdict(set)
    for layer,expert in initial:
        seeds[layers[layer]].add(expert)
    for g,cache in caches.items():
        require(sum(len(seeds.get((g,k),())) for k in owners[g]) <= capacities[g], "Переполнение при импорте")
    for (g,owner),ids in sorted(seeds.items()):
        caches[g].plan(owner, sorted(ids), len(ids), 0, lambda n:0, tick=False)
    for layer,ids in records:
        g,owner = layers[layer]
        misses, cpu = caches[g].plan(owner,ids,8,0,lambda n:0,tick=layer==owner)
        require(cpu == 0, "Ненулевая доля CPU")
        yield len(set(ids))-misses, misses, misses*sizes[g]


def synthetic(cache):
    layers = {0:(0,0),1:(0,0)}
    stream = [(layer,tuple(range(7))+(e,)) for layer,e in [(0,7),(1,7),(0,8),(0,7)]]
    result = list(simulate(cache,layers,[8],[100],stream))
    require(result == [(0,8,800),(8,0,0),(7,1,100),(7,1,100)],
            "Пустой кэш, общий владелец, вытеснение или возврат")
    initial = [(0,e) for e in range(8)]+[(1,7)]
    result = list(simulate(cache,layers,[8],[100],stream,initial))
    require(result == [(8,0,0),(8,0,0),(7,1,100),(7,1,100)], "Начальное заполнение")
    try:
        list(simulate(cache,layers,[2],[100],stream,[(0,2),(0,3),(0,4)]))
    except ValueError:
        return True
    raise ValueError("Превышение квоты не обнаружено")


def metrics(events):
    hits, misses, uploaded = map(sum,zip(*events))
    return dict(hits=hits,misses=misses,bytes=uploaded,hit_rate=hits/(hits+misses))


def diagnose(run, dest):
    tuner = p.q.ROOT/"scripts/moe-cache-tune.py"
    require(sha(tuner)==p.TARGET["sha256"][tuner.name], "Другая версия тюнера")
    cache = runpy.run_path(str(tuner))["ClassLRU"]
    synthetic(cache)
    empty = e3.verify_controls(run)
    evidence = read_json(dest/"evidence.json")
    require(run.name == evidence["run"] and evidence["verified_events"], "Несогласованная серия")
    index = read_json(dest/"profiles/index.json")
    chosen = read_json(dest/"selection.json")
    require(chosen["profile_index_sha256"] == sha(dest/"profiles/index.json"), "Изменён индекс")
    output = {}
    for row in p.rows(run/"validated.jsonl"):
        family = row["family_id"]
        cat = family[3:-3]
        if cat not in chosen["priority"] or int(family[-2:])>3 or row["variant_id"]!="base":
            continue
        decode = audit.check_attempt(run,row,empty,False)
        trace = p.study.parse_mct((run/"traces"/row["load_id"]/"routing.mct").read_bytes())
        args = (cache,trace.layers,p.PLAN["code0"]["trace_slots"],trace.expert_bytes)
        visible = list(simulate(*args,trace.records))
        request = metrics(visible[len(empty):])
        actual = row["timings"]["moe_cache_hits"]/row["request_lookups"]
        total_bytes = row["delta"]["moe_cache_uploaded_bytes_total"]
        result = dict(hidden_prefill=row["untraced_tokens"],visible_request=request,observed_hit_rate=actual,
                      hit_error_pp=100*(request["hit_rate"]-actual),observed_bytes_including_probe=total_bytes,
                      byte_error=metrics(visible)["bytes"]/total_bytes-1,decode_only={})
        for label in ("P0","PG",chosen["selected"][cat]["policy"]):
            pairs = []
            if label!="P0":
                spec = index["profiles"][cat][label]
                path = dest/"profiles"/spec["file"]
                require(sha(path)==spec["sha256"], "Изменён CSV")
                pairs = [tuple(map(int,line.split(","))) for line in path.read_text("ascii").splitlines()]
            events = list(simulate(cache,trace.layers,index["slots"],trace.expert_bytes,decode,pairs))
            result["decode_only"][label] = dict(full=metrics(events), first32=metrics(events[:32*40])
                                               if row["steps"]>=32 else None)
        output[family] = result
    require(len(output)==6, "Нет шести контрольных трасс")
    save(dest/"simulation.json",dict(tuner_sha256=sha(tuner),synthetic=True,calibrated=False,
         reason="R1 only. No R4 state or per-step events. Decode starts from hypothetical profiles.",
         families=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    diagnose(args.run,args.out)
