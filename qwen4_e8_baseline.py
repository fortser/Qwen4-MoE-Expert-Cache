"""Run the five corrective baseline pairs required after a deviation from E6."""
import argparse
import ctypes
from pathlib import Path
from statistics import median

import qwen4_e8 as e8
import qwen4_expert_cache as q


def run(out, hours):
    plan = e8.read(out/"plan.json")
    manifest = e8.read(out/"manifest.json")
    baseline = e8.read(out/"baseline.json")
    diagnostics = [b for b in e8.read(out/"schedule.json") if b.get("diagnostic")]
    deadline = q.CLOCK()+hours*3600
    with e8.project_lock():
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            e8.verify_series(out, manifest)
            source = Path(__file__).resolve()
            copy = out/"sources"/source.name
            if copy.exists():
                q.require(q.sha(copy) == q.sha(source), "Изменился код повторного контроля")
            else:
                copy.write_bytes(source.read_bytes())
            corpus = {row["id"]: row for row in e8.rows(out/"corpus.jsonl")}
            previous = {r["block"]: r for r in e8.rows(out/"blocks.jsonl")}
            for b in diagnostics:
                prior = previous.get(b["id"], {})
                if prior.get("state") == "accepted":
                    continue
                q.require(q.CLOCK()+e8.forecast(b, out) <= deadline, "Недостаточно времени для целой пары")
                e8.run_block(out, b, plan, manifest, corpus, prior.get("attempt"))
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    evidence = {r["block"]: r for r in e8.rows(out/"blocks.jsonl") if r["state"] == "accepted"}
    attempts = {evidence[b["id"]]["attempt"]: b["id"] for b in diagnostics}
    result = {}
    for row in e8.rows(out/"metrics.jsonl"):
        if row["attempt"] in attempts:
            result.setdefault(row["kind"], {}).setdefault(row["block"], {})[row["variant"]] = row
    summary = {}
    originals = {(r["kind"], r["variant"]): r for r in baseline["current"]}
    for kind, pairs in result.items():
        values = []
        for pair in pairs.values():
            for name in ("0", "5120"):
                row, original = pair[name], originals[kind, name]
                q.require(all(row[k] == original[k] for k in ("input", "output", "rendered_sha",
                                                              "tokens_sha", "response_sha", "finish")),
                          f"Несопоставимый повтор {kind}/{name}")
            q.require(pair["0"]["tokens_sha"] == pair["5120"]["tokens_sha"], "Различаются входы пары")
            values.append(pair["5120"]["decode"]/pair["0"]["decode"])
        summary[kind] = dict(ratios=values, median_ratio=median(values), at_least_2=sum(v >= 2 for v in values),
                             speed0=median([p["0"]["decode"] for p in pairs.values()]),
                             speed5120=median([p["5120"]["decode"] for p in pairs.values()]))
    project = summary["project"]
    ok = len(project["ratios"]) >= 5 and project["median_ratio"] >= 2 and project["at_least_2"] >= 4
    e8.atomic(out/"baseline-diagnostics.json", dict(admitted=ok, summary=summary, attempts=attempts,
                                                   source_sha=q.sha(source)))
    baseline.setdefault("within_e6", baseline["admitted"])
    baseline.update(admitted=ok, followup=summary)
    e8.atomic(out/"baseline.json", baseline)
    q.say(f"Контроль project: {project['median_ratio']:.3f}×, {project['at_least_2']}/5 не ниже 2×")
    return 0 if ok else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True, type=Path)
    parser.add_argument("--hours", type=float, default=3)
    args = parser.parse_args()
    raise SystemExit(run(args.resume.resolve(), args.hours))
