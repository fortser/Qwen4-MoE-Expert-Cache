"""Recheck E2 evidence and compute diagnostic statistics, without running inference."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median, quantiles

import qwen4_pilot as pilot
import qwen4_specialization as study
from qwen4_expert_cache import digest, require, save, sha

QUOTAS = (8, 16, 26, 32, 48, 64)
GROUPS = (range(16), range(16, 24), range(24, 40))


def describe(values):
    return dict(mean=mean(values), median=median(values),
                q3=quantiles(values, n=4, method="inclusive")[2], maximum=max(values))


def gini(values):
    ordered = sorted(values)
    n = len(ordered)
    require(n and min(ordered) >= 0 and sum(ordered) > 0, "Пустое распределение")
    return sum((2*i-n-1)*x for i,x in enumerate(ordered, 1)) / (n*sum(ordered))


def normalize(counts):
    total = sum(counts.values())
    require(total > 0, "Нет наблюдений декода")
    return Counter({k:v/total for k,v in counts.items()})


def ranking(weights):
    return [sorted(((layer, i) for i in range(256)), key=lambda k: (-weights[k], k[1]))
            for layer in range(40)]


def budget_sets(weights, by_layer):
    for quota in QUOTAS:
        yield str(quota), [p for layer in by_layer for p in layer[:quota]]
    # Hypothetical half-budget, same number of equal-size slices in each group.
    # Restrict each layer to <= 64 to respect the existing seed limit.
    adaptive = []
    for group in GROUPS:
        pool = [p for layer in group for p in by_layer[layer][:64]]
        pool.sort(key=lambda p: (-weights[p], p))
        adaptive.extend(pool[:32*len(group)])
    yield "adaptive32", adaptive


def transfer(families, early=None):
    # Each family's three normalized scenarios contribute equally. Repeats never train the profile.
    distributions = {name:normalize(sum(items, Counter())) for name, items in families.items()}
    pooled = normalize(sum(distributions.values(), Counter()))
    layers = []
    for layer, pairs in enumerate(ranking(pooled)):
        probs = [pooled[p]*40 for p in pairs]
        require(math.isclose(sum(probs), 1), "Слой наблюдался не на всех шагах")
        layers.append(dict(layer=layer, gini=gini(probs),
                           effective_experts=math.exp(-sum(p*math.log(p) for p in probs if p)),
                           coverage={str(k):sum(probs[:k]) for k in QUOTAS}))
    scores = defaultdict(dict)
    early_scores = {}
    for name, test in distributions.items():
        train = sum((d for other,d in distributions.items() if other != name), Counter())
        for label, pairs in budget_sets(train, ranking(train)):
            scores[label][name] = sum(test[p] for p in pairs)
            if label == "64" and early:
                start = normalize(sum(early[name], Counter()))
                early_scores[name] = sum(start[p] for p in pairs)
    return dict(layers=layers, mean_layer_gini=mean(x["gini"] for x in layers),
                pooled_gini=gini([pooled[l,e] for l in range(40) for e in range(256)]),
                first_eight_coverage_64=early_scores,
                coverage={k:dict(mean=mean(v.values()), by_family=v) for k,v in scores.items()})


def verify_events(path, row, records, offset):
    with gzip.open(path, "rt", encoding="utf8") as f:
        for index, (layer, ids) in enumerate(records):
            for expert in ids:
                event = json.loads(next(f))
                require((event["request_id"], event["record_index"], event["token_pos"],
                         event["layer"], event["owner"], event["expert_id"]) ==
                        (row["request_id"], offset+index, index//40+1, layer, layer, expert),
                        "Событие не совпадает с MCT")
        require(not f.readline(), "Лишнее событие")


def verify_lookups(records, empty, row):
    # A batched lookup counts each distinct expert just once for that layer.
    probe = sum(len(set(ids)) for _, ids in empty)
    observed = sum(len(set(ids)) for _, ids in records[len(empty):])
    timing, delta = row["timings"], row["delta"]
    hits, misses = timing["moe_cache_hits"], timing["moe_cache_misses"]
    require(hits + misses == observed, "Счётчики запроса расходятся с MCT")
    require(delta["moe_cache_hits_total"] == hits and delta["moe_cache_misses_total"] == misses + probe,
            "Расхождение служебных обращений")
    return observed


def check_attempt(out, row, empty, check_events):
    folder = out/"traces"/row["load_id"]
    meta = study.read_json(folder/"load.json")
    require(meta["exit"] == 0 and "conflict" not in meta, "Нештатный выход")
    pilot.verify_server(folder, meta)
    summary = study.read_json(folder/"routing.json")
    path = folder/"routing.mct"
    require(sha(path) == summary["sha256"] and path.stat().st_size == row["trace_bytes"], "SHA-256 MCT")
    trace = study.parse_mct(path.read_bytes())
    row["request_lookups"] = verify_lookups(trace.records, empty, row)
    request = study.read_json(folder/"request.json")
    require(all(row[k] == v for k,v in request.items()), "Метрики запроса изменились")
    require(sha(folder/"response.txt") == row["response_sha256"], "Изменён ответ")
    prompt = study.read_json(folder/"input.json")
    require(len(prompt["tokens"]) == row["input"] and digest(prompt["prompt"]) == row["prompt_sha256"]
            and digest(prompt["rendered"]) == row["rendered_sha256"], "Изменён вход")
    widths = pilot.prompt_blocks((folder/"engine.log").read_text(encoding="utf8", errors="replace"), row["input"])
    records = pilot.decode(trace, empty, row, widths)
    require(row["routing_sha256"] == summary["routing_sha256"] == digest(json.dumps(records)),
            "Декод изменился")
    require(len(records) == 40*row["steps"] and row["steps"] > 0, "Нет полных шагов")
    require(row["delta"]["n_decode_total"] == len(widths)+row["steps"], "Счётчик вызовов декода")
    events = out/"events"/(row["load_id"]+".jsonl.gz")
    if check_events:
        verify_events(events, row, records, len(trace.records)-len(records))
    row["events_bytes"] = events.stat().st_size
    row["untraced_tokens"] = sum(w for w in widths if w > 32)
    return records


def compare_repeat(first, records_a, row, records_b):
    shared = min(len(records_a), len(records_b))
    matching = sum(set(a[1]) == set(b[1]) for a,b in zip(records_a, records_b))
    return dict(parent=first["load_id"], load=row["load_id"],
                same_answer=first["response_sha256"] == row["response_sha256"],
                same_route=first["routing_sha256"] == row["routing_sha256"],
                same_sets=len(records_a) == len(records_b) == matching,
                equal_sets_fraction=matching/shared, shared_steps=shared//40,
                wall_delta_s=row["wall_s"]-first["wall_s"])


def report(out, check_events=False):
    manifest = study.read_json(out/"manifest.json")
    for name, expected in manifest["hashes"].items():
        require(sha(out/("plan.json" if name == "manifest.json" else name)) == expected, "Снимок " + name)
    require(sha(out/"preflight.json") == manifest["preflight_sha256"], "Изменён preflight")
    attempts = pilot.rows(out/"attempts.jsonl")
    accepted = {r["load_id"] for r in attempts if r["state"] == "accepted"}
    rows = [r for r in pilot.rows(out/"metrics.jsonl") if r["load_id"] in accepted]
    controls = {r["variant_id"]:r for r in rows if r["family_id"] == "control"}
    require(set(controls) == set(pilot.PILOT["extra_checks"]), "Неполный контроль")
    empty = pilot.read_empty(out)
    require(sha(out/"traces/empty/routing.mct") ==
            study.read_json(out/"traces/empty/routing.json")["sha256"], "Изменена пустая трасса")
    for name in ("one_token", "early_eos"):
        row = controls[name]
        folder = out/"traces"/row["load_id"]
        widths = pilot.prompt_blocks((folder/"engine.log").read_text(encoding="utf8", errors="replace"), row["input"])
        trace = study.parse_mct((folder/"routing.mct").read_bytes())
        verify_lookups(trace.records, empty, row)
        require(len(pilot.decode(trace, empty, row, widths)) == row["steps"]*40, "Контроль")
    require(controls["one_token"]["steps"] == 0 and controls["early_eos"]["finish"] == "stop",
            "Нарушение границ")
    main = [r for r in rows if r["family_id"] != "control"]
    corpus = {r["category"]+"/"+r["variant_id"]:r for r in pilot.rows(out/"corpus.jsonl")}
    order = pilot.schedule(corpus)
    require(len(main) == len(order) == 32, "Серия ещё не завершена")
    families = defaultdict(list)
    early = defaultdict(list)
    originals = {}
    repeats = []
    observations = []
    for i, (row, (ident, job)) in enumerate(zip(main, order)):
        require(row["load_id"].split("-retry")[0] == ident and row["prompt_sha256"] == job["prompt_sha256"],
                "Неверный порядок или текст")
        records = check_attempt(out, row, empty, check_events)
        counts = study.frequencies(records)
        fields = ("load_id", "parent_id", "input", "output", "steps", "finish", "untraced_tokens", "request_lookups",
                  "load_s", "prefill_s", "decode_s", "close_s", "verify_s", "wall_s", "ttft_s",
                  "trace_bytes", "events_bytes", "folder_bytes", "routing_sha256", "response_sha256")
        observations.append({k:row[k] for k in fields})
        if i < 24:
            families[job["category"]].append(normalize(counts))
            require(len(records) >= 8*40, "Нет восьми полных шагов для раннего окна")
            early[job["category"]].append(normalize(study.frequencies(records[:8*40])))
            originals[row["prompt_sha256"]] = row, records
        else:
            first, reference = originals[row["prompt_sha256"]]
            repeats.append(compare_repeat(first, reference, row, records))
    require(len(families) == 8 and all(len(v) == 3 for v in families.values()), "Состав семейств")
    measures = ("load_s","prefill_s","decode_s","close_s","verify_s","ttft_s","wall_s",
                "trace_bytes","events_bytes","folder_bytes","steps","input","output")
    stats = {k:describe([row[k] for row in main]) for k in measures}
    failures = [r for r in attempts if r["state"] == "excluded" and r["family_id"] != "control"]
    block = [r for r in attempts if r["family_id"] != "control"]
    elapsed = (datetime.fromisoformat(block[-1]["utc"]) - datetime.fromisoformat(block[0]["utc"])).total_seconds()
    return dict(run=out.name, verified_events=check_events, excluded=len(failures), observations=observations,
                build=manifest["plan"]["target"]["revision"], hashes=manifest["hashes"],
                retry_fraction=len(failures)/(32+len(failures)), elapsed_s=elapsed,
                disk_bytes=sum(f.stat().st_size for f in out.rglob("*") if f.is_file() and f.name != "summary.json"),
                stats=stats, peak_gpu_mib=max(r["peak_mib"] for r in main),
                min_free_ram_mib=min(r["min_ram_mib"] for r in main), stops=Counter(r["finish"] for r in main),
                probe_lookups=sum(len(set(ids)) for _, ids in empty),
                request_lookups=sum(r["request_lookups"] for r in main),
                decode_steps=sum(r["steps"] for r in main), untraced_prompt_tokens=sum(r["untraced_tokens"] for r in main),
                input_tokens=sum(r["input"] for r in main), repeated=repeats,
                projection_460=dict(mean_hours=460*elapsed/32/3600,
                                    slow_hours=460*stats["wall_s"]["q3"]*(32+len(failures))/32/3600,
                                    gib=460*sum(r["folder_bytes"]+r["events_bytes"] for r in main)/32/(1<<30)),
                diagnostics=transfer(families, early))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check-events", action="store_true")
    args = parser.parse_args()
    result = report(args.run, args.check_events)
    save(args.run/"summary.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("diagnostics","observations")}, indent=2))
