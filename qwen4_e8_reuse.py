"""Prepare the five-turn, fixed-history E8 reuse block."""
from dataclasses import replace
import json

import qwen4_e8 as e8
from qwen4_e8_inputs import calibrate, identify, render, tokenize
from qwen4_e8_selection import block
import qwen4_expert_cache as q


def schedule(plan, cfg):
    modes = [("off", replace(cfg, reuse=False)), ("on", replace(cfg, reuse=True))]
    return [block("reuse", f"{target}-r{i}", modes if i % 2 else modes[::-1],
                  [e8.job(f"mixed-{j}", 384, target, seed) for j in range(1, 6)], target=target, round=i)
            for target in (8192, 65536, 98304)
            for i, seed in enumerate(plan["corpus_seeds"], 1)]


def message(role, content):
    return dict(role=role, content=content)


def answer(values):
    return message("assistant", json.dumps(values, ensure_ascii=False))


def histories(port, plan, target, seed):
    base = calibrate(port, e8.job("lookup", 128, target, seed), plan["input_tolerance"])
    project = base["messages"]
    expected = base["expected"]
    key, value = next(iter(expected.items()))
    confirm = dict(reference=value)
    revised = dict(reference=value, mode="hold")
    secondary = dict(reference=f"maintenance-{seed}", mode="inspect")
    h1 = project
    h2 = h1+[answer(expected), message("user",
        f"For the same project, return the value of {key} as a JSON object with the key reference.")]
    h3 = h2+[answer(confirm), message("user",
        "Correction to the dispatch rule: the mode is now hold. Reply with reference and mode as JSON.")]
    h4 = [message("user", f"Independent project, maintenance yard. Reference is {secondary['reference']}. "
                          "Mode is inspect. Return the reference and mode as JSON.")]
    h5 = h3+[answer(revised), *h4, answer(secondary), message("user",
        "Return to the first dispatch project. Give its reference and the latest mode as JSON.")]
    tokens = [tokenize(port, render(port, msg)) for msg in (h1, h2)]
    prefix = next((i for i, (a,b) in enumerate(zip(*tokens)) if a != b), min(map(len, tokens)))
    q.require(prefix >= .95*len(tokens[1]), "Общий префикс хода 2 короче 95%")
    rows = []
    for i, (messages, result) in enumerate(zip((h1, h2, h3, h4, h5),
                                               (expected, confirm, revised, secondary, revised)), 1):
        item = e8.job(f"mixed-{i}", 384, target, seed)
        rows.append(dict(item, id=e8.input_id(item), messages=messages, identity=identify(port, messages),
                         expected=result, common_prefix=prefix if i == 2 else None))
    return rows


def prepare(out, plan, matrix):
    path = out/"reuse-corpus.jsonl"
    saved = {r["id"]: r for r in e8.rows(path)}
    missing = [b for b in matrix if any(e8.input_id(j) not in saved for j in b["jobs"])]
    if missing:
        e8.observe(out, plan)
        ident = "reuse-calibration-"+e8.stamp()
        with e8.open_server(out, ident, e8.Config(5120), plan) as (port, _):
            for b in missing:
                first = b["jobs"][0]
                for r in histories(port, plan, first["target"], first["seed"]):
                    if r["id"] not in saved:
                        q.append(path, r)
                        saved[r["id"]] = r
    manifest = out/"reuse-corpus.json"
    data = dict(sha=q.sha(path), records=len(saved))
    if manifest.exists():
        q.require(e8.read(manifest) == data, "Изменился корпус повторного KV")
    else:
        e8.atomic(manifest, data)
    return saved


def evaluate(out, blocks):
    reference = {r["id"]: r for r in e8.rows(out/"reuse-corpus.jsonl")}
    tasks = []
    for b in blocks:
        modes = {v["name"]: v for v in b["variants"]}
        for cold, warm in zip(modes["off"]["requests"], modes["on"]["requests"]):
            expected = reference[e8.input_id(cold)]["expected"]
            entry = dict(block=b["block"], turn=cold["request"], input=cold["input"], cached=warm["cached"],
                         cached_fraction=warm["cached"]/warm["input"],
                         saving=1-warm["total_s"]/cold["total_s"], ttft_off=cold["ttft_s"], ttft_on=warm["ttft_s"])
            for mode, row in [("off", cold), ("on", warm)]:
                try:
                    path = out/"loads"/row["load"]/f"request-{row['request']}"/"response.txt"
                    entry[f"correct_{mode}"] = e8.read(path) == expected
                except ValueError:
                    entry[f"correct_{mode}"] = False
            tasks.append(entry)
    return tasks
