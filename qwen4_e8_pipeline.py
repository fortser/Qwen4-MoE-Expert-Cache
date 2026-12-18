"""Continue E8 after the running context matrix and checkpoint each measured stage."""
import argparse
import contextlib
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time

import qwen4_e8 as e8
import qwen4_expert_cache as q


WINDOWS = (("cache", 8), ("ubatch", 4), ("mtp", 8), ("reuse", 6), ("confirm", 8), ("pi", 6))


def report(run):
    subprocess.run([sys.executable, "-X", "utf8", "-B", str(e8.ROOT/"qwen4_e8_report.py"),
                    "--run", str(run), "--verify"], cwd=e8.ROOT, check=True)


@contextlib.contextmanager
def pipeline_lock(run):
    with (run/"pipeline.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def context_ready(run, hours):
    expected = {r["id"] for r in e8.read(run/"schedule.json") if r["stage"] == "context"}
    deadline = q.CLOCK()+hours*3600
    prior = set()
    while q.CLOCK() < deadline:
        latest = {r["block"]:r for r in e8.rows(run/"blocks.jsonl") if r["stage"] == "context"}
        complete = {key for key, record in latest.items() if record["state"] == "accepted"}
        if complete != prior:
            if not expected <= complete:
                report(run)
            e8.event(run, "pipeline.jsonl", stage="context", state="checkpoint", complete=len(complete),
                     scheduled=len(expected))
            prior = complete
        if expected <= complete:
            return
        failed = [r for r in latest.values() if r["state"] == "excluded"]
        q.require(not failed, f"Контекстный блок остановился: {failed[-1]['reason']}" if failed else "")
        time.sleep(20)
    raise TimeoutError("Истекло окно ожидания контекстной серии")


def completed(run, stage):
    if stage == "confirm":
        return (run/"decision.json").is_file()
    if stage == "pi":
        return all((run/f"pi-{i}.json").is_file() for i in range(1, 4))
    return (run/f"selection-{stage}.json").is_file()


def close_interrupted(run, stage):
    """Called with both locks held, after the previous server has gone away."""
    states = {r["block"]: r for r in e8.rows(run/"blocks.jsonl")}
    reason = "После перерыва нет процесса и завершающей записи. Повтор блока целиком."
    for record in states.values():
        if record["stage"] != stage or record["state"] != "running":
            continue
        loads = {r["load"]: r for r in e8.rows(run/"attempts.jsonl")
                 if r["attempt"] == record["attempt"]}
        for row in loads.values():
            if row["state"] != "excluded":
                q.append(run/"attempts.jsonl", dict(row, utc=e8.utc(), state="excluded", reason=reason))
        q.append(run/"blocks.jsonl", dict(record, utc=e8.utc(), state="excluded", reason=reason))


def resume_control(run, stage):
    with e8.project_lock():
        manifest = e8.read(run/"manifest.json")
        e8.verify_series(run, manifest)
        q.require(not q.server_pids(), "Есть активный llama-server")
        close_interrupted(run, stage)
        report(run)
        base = next(b for b in e8.read(run/"schedule.json") if b["id"] == "baseline-1")
        cfg = next(v for v in base["variants"] if v["name"] == "5120")
        block = dict(base, id="baseline-resume-"+e8.stamp(), variants=[cfg])
        corpus = {r["id"]: r for r in e8.rows(run/"corpus.jsonl")}
        e8.run_block(run, block, e8.read(run/"plan.json"), manifest, corpus, None)
        expected = {r["kind"]: r for r in e8.read(run/"baseline.json")["current"] if r["variant"] == "5120"}
        results = [r for r in e8.rows(run/"metrics.jsonl") if r["block"] == block["id"]]
        q.require(len(results) == 3 and all(
            r[key] == expected[r["kind"]][key] for r in results
            for key in ("tokens_sha", "response_sha", "output", "finish")), "Изменился короткий контроль")
        e8.event(run, "pipeline.jsonl", stage=stage, state="resume_verified", control=block["id"])


def pipeline(run, context_hours):
    stage = "context"
    with pipeline_lock(run):
        history = list(e8.rows(run/"pipeline.jsonl"))
        if history and history[-1]["state"] == "running":
            interrupted = history[-1]["stage"]
            if not completed(run, interrupted):
                resume_control(run, interrupted)
        e8.event(run, "pipeline.jsonl", stage=stage, state="watching", pid=os.getpid())
        try:
            context_ready(run, context_hours)
            for stage, hours in WINDOWS:
                if completed(run, stage):
                    continue
                name = "qwen4_e8_pi.py" if stage == "pi" else "qwen4_e8_followup.py"
                argv = [sys.executable, "-X", "utf8", "-B", "-u", str(e8.ROOT/name),
                        "--resume", str(run), "--hours", str(hours)]
                if stage != "pi":
                    argv.extend(["--stage", stage])
                e8.event(run, "pipeline.jsonl", stage=stage, state="running", argv=argv)
                with (run/f"pipeline-{stage}.log").open("ab") as log:
                    status = subprocess.call(argv, cwd=e8.ROOT, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT)
                report(run)
                q.require(status == 0 and completed(run, stage), f"{stage} остановлен с кодом {status}")
                e8.event(run, "pipeline.jsonl", stage=stage, state="accepted")
        except BaseException as error:
            e8.event(run, "pipeline.jsonl", stage=stage, state="excluded", reason=str(error) or type(error).__name__)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True, type=Path)
    parser.add_argument("--wait-context-hours", type=float, default=8)
    args = parser.parse_args()
    pipeline(args.resume.resolve(), args.wait_context_hours)
