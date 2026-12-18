"""Run the dependent E8 matrices after the context stage."""
import argparse
import ctypes
from dataclasses import replace
import math
from pathlib import Path
import shutil
import time

import qwen4_e8 as e8
import qwen4_e8_selection as selection
import qwen4_e8_reuse as reuse
import qwen4_e8_confirm as confirm
import qwen4_expert_cache as q
from qwen4_e8_report import accepted


def previous(out):
    return {r["block"]: r for r in e8.rows(out/"blocks.jsonl")}


def selected_blocks(out, matrix):
    requested = {b["id"] for b in matrix}
    return [b for b in accepted(out, False) if b["block"] in requested]


def wait_for_release(out, block_id, plan):
    last = previous(out)[block_id]
    records = [row for row in e8.rows(out/"attempts.jsonl") if row["attempt"] == last["attempt"]]
    meta = e8.read(out/"loads"/records[-1]["load"]/"load.json")
    deadline = q.CLOCK()+60
    while meta["pid"] in q.server_pids() or q.ram()["available"] < plan["ram_min_mib"]:
        q.require(q.CLOCK() < deadline, "После остановки не освободились ресурсы сервера")
        time.sleep(1)


def execute(out, plan, manifest, matrix, stage, part, deadline, *, optional=False, corpus=None):
    filename = out/f"schedule-{stage}-{part}.json"
    if filename.exists():
        q.require(e8.read(filename) == matrix, f"Изменилось расписание {stage}/{part}")
    else:
        e8.atomic(filename, matrix)
    old = previous(out)
    missing = [b for b in matrix if old.get(b["id"], {}).get("state") != "accepted"]
    if optional:
        revision = out/"revision-mtp-audit.json"
        retry = e8.read(revision)["retry_attempts"] if revision.exists() else []
        missing = [b for b in missing if old.get(b["id"], {}).get("state") != "excluded"
                   or old[b["id"]]["attempt"] in retry]
    if not missing:
        return selected_blocks(out, matrix)
    if corpus is None:
        corpus = e8.calibrate_series(out, plan, missing)
    prior_failure = None
    for b in missing:
        q.require(q.CLOCK()+e8.forecast(b, out) <= deadline, f"Время до блока {b['id']} исчерпано")
        last = old.get(b["id"], {})
        try:
            e8.run_block(out, b, plan, manifest, corpus, last.get("attempt"))
            prior_failure = None
        except q.EnvironmentChanged as error:
            if not optional or str(error) != f"Два отсчёта VRAM ниже {plan['loaded_stop_mib']} МиБ":
                raise
            q.say(f"Вариант {b['id']} остановлен по памяти")
            wait_for_release(out, b["id"], plan)
            if stage == "mtp":
                break
        except (ValueError, OSError, KeyError) as error:
            if not optional or str(error) == prior_failure or str(error).startswith("Занят llama-server"):
                raise
            prior_failure = str(error)
            q.say(f"Вариант {b['id']} не допущен: {error}")
    return selected_blocks(out, matrix)


def cfg_by_name(matrix, name):
    return next(e8.Config(**r["config"]) for b in matrix for r in b["variants"] if r["name"] == name)


def write_decision(out, stage, result, cfg):
    record = dict(result, config=vars(cfg))
    filename = out/f"selection-{stage}.json"
    if filename.exists():
        q.require(e8.read(filename) == record, f"Изменилось зафиксированное решение {stage}")
    else:
        e8.atomic(filename, record)
    return record


def auto_boundary_memory_stop(out, matrix, plan):
    ids = {b["id"] for b in matrix if any(v["name"] == "alternate" and v["config"]["cache"] == "auto"
                                         for v in b["variants"])}
    reason = f"Два отсчёта VRAM ниже {plan['loaded_stop_mib']} МиБ"
    excluded = {r["attempt"] for r in previous(out).values()
                if r["block"] in ids and r["state"] == "excluded" and r.get("reason") == reason}
    for row in e8.rows(out/"attempts.jsonl"):
        if row["attempt"] in excluded and row["state"] == "excluded" and row["variant"] == "alternate":
            return {k: row[k] for k in ("block", "attempt", "load", "reason")}
    return None


def run_cache(out, plan, perform):
    matrix = selection.cache_matrix(plan)
    blocks = perform(matrix, "screen")
    result = selection.select(blocks, "5120", ["4096", "Auto"], plan, lambda v: v["session_s"], (8192, 65536))
    best = result["selected"] if result["selected"] != "5120" else result["best"]
    if best != "5120":
        compare = selection.cache_boundary(plan, cfg_by_name(matrix, best))
        stop = auto_boundary_memory_stop(out, compare, plan)
        if stop is None:
            try:
                perform(compare, "boundary-fit")
            except q.EnvironmentChanged:
                stop = auto_boundary_memory_stop(out, compare, plan)
                if stop is None:
                    raise
        result["boundary"] = [b["block"] for b in selected_blocks(out, compare)]
        if stop is not None:
            result["boundary_stop"] = stop
            result["selected"] = "5120"
    if best != "4096":
        result["reserve_probe"] = [b["block"] for b in perform([
            selection.block("cache", f"reserve-r{i}", [("4096", e8.Config(4096))],
                            selection.cache_jobs(119488, seed), target=119488, round=i)
            for i, seed in enumerate(plan["corpus_seeds"], 1)
        ], "reserve", optional=True)]
    return write_decision(out, "cache", result, cfg_by_name(matrix, result["selected"]))


def run_ubatch(out, plan, perform):
    cfg = e8.Config(**e8.read(out/"selection-cache.json")["config"])
    matrix = selection.ubatch_matrix(plan, cfg)
    blocks = perform(matrix, "screen")
    result = selection.select(blocks, "1024", ["512", "2048"], plan, selection.total_queries, (8192, 65536))
    winner = cfg_by_name(matrix, result["selected"])
    if winner.ub != 1024:
        compare = selection.boundary("ubatch", plan, cfg, winner,
                                     lambda n, seed: [e8.job("code", 300, n, seed, True)])
        result["boundary"] = [b["block"] for b in perform(compare, "boundary")]
    return write_decision(out, "ubatch", result, winner)


def run_mtp(out, plan, perform):
    cfg = e8.Config(**e8.read(out/"selection-ubatch.json")["config"])
    candidates = selection.mtp_probe(plan, cfg)
    states = previous(out)
    guard = f"Два отсчёта VRAM ниже {plan['loaded_stop_mib']} МиБ"
    stopped = [b["id"] for b in candidates if states.get(b["id"], {}).get("reason") == guard]
    if stopped:
        probes = selected_blocks(out, candidates)
    else:
        probes = perform(candidates, "probe", optional=True)
    allowed = {int(v["name"]) for b in probes for v in b["variants"]
               if v["memory_admitted"] and v["fixed_length"]}
    q.require(0 in allowed, "MTP Off не прошёл допуск")
    result = dict(admitted=sorted(allowed), selected="0", memory_stop=stopped)
    working_cfg = cfg
    failed = set(range(1, 5))-allowed
    for ub in (cfg.ub, 512):
        if not failed:
            break
        fallback = e8.Config(4096, ub=ub)
        seed = plan["corpus_seeds"][0]
        diagnostics = [selection.block("mtp", f"fallback-4096-ub{ub}-{d}",
                       [("0", fallback), (str(d), replace(fallback, depth=d))],
                       [e8.job("copy", 256, 8192, seed, True)], target=8192) for d in sorted(failed)]
        results = perform(diagnostics, f"fallback-4096-ub{ub}", optional=True)
        result[f"fallback_ub_{ub}"] = [b["block"] for b in results]
        passed = {int(v["name"]) for b in results for v in b["variants"]
                  if all(mode["memory_admitted"] and mode["fixed_length"] for mode in b["variants"])}
        if len(allowed) == 1 and len(passed) > 1:
            allowed = passed
            cfg = fallback
            result["diagnostic_config"] = vars(cfg)
            result["diagnostic_admitted"] = sorted(allowed)
        failed -= passed
        if ub == 512:
            break
    if len(allowed) > 1:
        names = [str(d) for d in sorted(allowed-{0})]
        matrix = selection.mtp_matrix(plan, cfg, allowed)
        blocks = perform(matrix, "screen")
        generation = selection.select(blocks, "0", names, plan,
                                      lambda v: selection.total_queries(v, {"code", "agent"}), (8192,))
        copy = selection.select(blocks, "0", names, plan, lambda v: selection.total_queries(v, {"copy"}), (8192,))
        result.update(generation=generation, copy=copy)
        depths = {int(r["best"]) for r in (generation, copy)}-{0}
        if depths:
            length_matrix = selection.mtp_output_lengths(plan, cfg, depths)
            length_blocks = perform(length_matrix, "length")
            result["output_lengths"] = [b["block"] for b in length_blocks]
            candidate = generation["selected"]
            length_check = selection.select(length_blocks, "0", [candidate] if candidate != "0" else [],
                                            plan, lambda v: selection.total_queries(v, {"code"}), (16384,))
            if length_check["selected"] != "0":
                transfer = selection.mtp_transfer(plan, cfg, int(candidate))
                transfer_blocks = perform(transfer, "transfer")
                transfer_check = selection.select(transfer_blocks, "0", [candidate], plan,
                                                    selection.total_queries, (65536, 119488))
                result.update(transfer=transfer_check, selected=transfer_check["selected"])
    if cfg != working_cfg:
        result["diagnostic_depth"] = result["selected"]
        result["selected"] = "0"
    return write_decision(out, "mtp", result, replace(working_cfg, depth=int(result["selected"])))


def run_reuse(out, plan, perform):
    cfg = e8.Config(**e8.read(out/"selection-mtp.json")["config"])
    matrix = reuse.schedule(plan, cfg)
    corpus = reuse.prepare(out, plan, matrix)
    blocks = perform(matrix, "history", corpus=corpus)
    turns = reuse.evaluate(out, blocks)
    return write_decision(out, "reuse", dict(turns=turns), cfg)


def run_confirm(out, plan, perform):
    cfg = e8.Config(**e8.read(out/"selection-reuse.json")["config"])
    if cfg == selection.STOCK:
        decision = dict(status="stock_retained", pi_config=vars(selection.STOCK),
                        reason="Нет кандидата после отбора")
    else:
        effects = []
        for stage in ("cache", "ubatch", "mtp"):
            record = e8.read(out/f"selection-{stage}.json")
            if stage == "mtp":
                record = record.get("transfer", {})
            selected = next((r for r in record.get("results", []) if r["name"] == record["selected"]), None)
            if selected:
                effects = [-math.log1p(-s) for values in selected["pairs"].values() for s in values]
        schedule = confirm.matrix(cfg)
        power = confirm.clustered_power(effects, plan)
        e8.atomic(out/"confirm-power.json", dict(screen_effects=effects, simulated_power=power,
                  seed=plan["bootstrap_seed"], samples=plan["bootstrap_samples"],
                  limitation="Для мощности используется распределение пар синтетического корпуса отбора."))
        corpus = confirm.prepare(out, plan, schedule)
        blocks = perform(schedule, "projects", corpus=corpus)
        result = confirm.evaluate(blocks, schedule, plan)
        decision = dict(status=result["adoption_status"], pi_config=vars(selection.STOCK), candidate=vars(cfg),
                        confirmation=result, reason="Минимальный пилот даёт недостаточную мощность проверки качества")
    e8.atomic(out/"decision.json", decision)
    return decision


def freeze_sources(out):
    modules = ["qwen4_e8_followup.py", "qwen4_e8_selection.py", "qwen4_e8_reuse.py",
               "qwen4_e8_confirm.py", "qwen4_e8_pi.py", "qwen4_e8_report.py"]
    hashes = {name: q.sha(e8.ROOT/name) for name in modules}
    path = out/"followup-sources.json"
    if path.exists():
        q.require(e8.read(path) == hashes, "Изменился стенд отбора")
    else:
        for name in modules:
            shutil.copyfile(e8.ROOT/name, out/"sources"/name)
        e8.atomic(path, hashes)


def run(out, stage, hours):
    out = out.resolve()
    plan = e8.read(out/"plan.json")
    manifest = e8.read(out/"manifest.json")
    e8.verify_series(out, manifest)
    states = previous(out)
    q.require(all(states.get(b["id"], {}).get("state") == "accepted"
                  for b in e8.read(out/"schedule.json") if b["stage"] == "context"),
              "Контекстная серия ещё не завершена")
    deadline = q.CLOCK()+hours*3600
    commands = {"cache": run_cache, "ubatch": run_ubatch, "mtp": run_mtp, "reuse": run_reuse,
                "confirm": run_confirm}
    with e8.project_lock():
        freeze_sources(out)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            def perform(matrix, part, **options):
                return execute(out, plan, manifest, matrix, stage, part, deadline, **options)
            return commands[stage](out, plan, perform)
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("cache", "ubatch", "mtp", "reuse", "confirm"))
    parser.add_argument("--hours", required=True, type=float)
    args = parser.parse_args()
    print(run(args.resume, args.stage, args.hours))
