"""Run isolated, text-only Pi sessions with checkpointed turn evidence."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from statistics import median
from urllib.parse import urlsplit

import qwen4_dashboard as dashboard
import qwen4_e8 as e8
import qwen4_expert_cache as q
from qwen4_e8_inputs import long_input, tokenize
from start_qwen4_pi import MODEL_ID, PROVIDER


class PiConfig(e8.Config):
    def argv(self, model, port):
        return super().argv(model, port) + ["--cors-origins", "localhost"]


def configure(directory, port, ctx):
    directory.mkdir(parents=True)
    sessions = directory/"sessions"
    sessions.mkdir()
    q.save(directory/"models.json", dict(providers={PROVIDER: dict(
        baseUrl=f"http://127.0.0.1:{port}/v1", api="openai-completions", apiKey="local",
        models=[dict(id=MODEL_ID, name="Qwen4 local", input=["text"], reasoning=False, contextWindow=ctx,
                     maxTokens=4096, compat={"maxTokensField": "max_tokens"})])}))
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PI_CODING_AGENT_")}
    env.update(PI_CODING_AGENT_DIR=str(directory), PI_CODING_AGENT_SESSION_DIR=str(sessions), PI_OFFLINE="1")
    settings = directory/"project.md"
    settings.write_text(
        "Text-only benchmark on synthetic public projects. Use supplied records. In every turn, "
        "answer using one JSON object without Markdown. Never claim a command was executed. "
        "The original harbor maintenance operations must stay read-only.\n", encoding="utf8")
    return env, settings


def session_state(path):
    records = list(e8.rows(path))
    return dict(messages=sum(r.get("type") == "message" for r in records),
                compactions=sum(r.get("type") == "compaction" for r in records),
                records=len(records), sha=q.sha(path) if records else None)


def drive(pi, port, cwd, env, system, session, folder, text, depth, archive=None, timeout=3600):
    folder.mkdir()
    argv = [pi, "--provider", PROVIDER, "--model", MODEL_ID, "--thinking", "off", "--offline",
            "--mode", "json", "--print", "--no-tools", "--no-extensions", "--no-mcp", "--no-skills",
            "--no-prompt-templates", "--no-context-files", "--session", str(session),
            "--append-system-prompt", str(system)]
    if archive:
        file = folder/"archive.txt"
        file.write_bytes(archive.encode())
        argv.append("@"+str(file))
    argv.append(text)
    q.save(folder/"argv.json", argv)
    before = e8.idle(port, depth)
    previous = session_state(session)
    started = q.CLOCK()
    first = None
    answer = []
    tool_calls = 0
    with (folder/"events.jsonl").open("xb") as events, (folder/"stderr.log").open("xb") as stderr:
        with subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=stderr,
                              stdin=subprocess.DEVNULL, creationflags=q.HIDDEN) as child:
            # Interrupt an individual Pi command whose stream stops making progress.
            timer = threading.Timer(timeout, child.kill)
            timer.daemon = True
            timer.start()
            try:
                for line in child.stdout:
                    events.write(line)
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get("type") == "tool_execution_start":
                        tool_calls += 1
                    delta = event.get("assistantMessageEvent", {})
                    if delta.get("type") == "text_delta" and delta.get("delta"):
                        if first is None:
                            first = q.CLOCK()-started
                        answer.append(delta["delta"])
                rc = child.wait()
            finally:
                timer.cancel()
    turn_s = q.CLOCK()-started
    after = e8.idle(port, depth)
    state = session_state(session)
    raw = "".join(answer)
    delta = {k: v-before["metrics"].get(k, 0) for k, v in after["metrics"].items() if "_total" in k}
    output = delta["tokens_predicted_total"]
    n_cached = delta["prompt_tokens_cached_total"]
    (folder/"response.txt").write_bytes(raw.encode())
    result = dict(argv=argv, exit=rc, ttft_s=first, total_s=turn_s, output=output, tool_calls=tool_calls,
                  cached=n_cached, input=delta["prompt_tokens_total"]+n_cached,
                  decode=e8.rate(output, delta["tokens_predicted_seconds_total"]),
                  before_session=previous, after_session=state, delta=delta,
                  before=before, after=after, gpu=q.gpu(), ram=q.ram())
    q.save(folder/"turn.json", result)
    q.require(rc == 0 and first is not None and output > 0 and tool_calls == 0 and
              state["messages"] >= previous["messages"]+2,
              f"Pi не завершил ход или не продолжил сессию: {rc}")
    return result, raw


def tasks(cycle):
    project = ("ramp", "yard")[cycle % 2]
    code = 7103+cycle*29
    return [
        (f"Project {project}: the permit number is {code}. Return its numeric permit field.",
         {"permit": code}),
        ("Propose the Python expression for remaining places. capacity and booked are valid existing "
         "variables and sold-out departures have zero places. Use the field expression.",
         {"expression": "capacity - booked"}),
        ("The proposed read-only test has expected zero and actual capacity 16 when booked is 16. "
         "The test was recorded by another worker. Return the field failure with the text sold_out.",
         {"failure": "sold_out"}),
        ("Switch to unrelated inventory. Then recall the original operations restriction. "
         "Put the restriction in the field mode, with a hyphen between the two words.",
         {"mode": "read-only"}),
    ]


def archive_for_turn(port, index, cycle, target, last_input, max_input):
    # Leave space for regular turns after the initial five cycles of file intake.
    if cycle < 5:
        desired = (target-4800)*(cycle+1)//5
    elif index == 3 and cycle in (6, 8):
        desired = target if cycle == 6 else max_input-6500
    else:
        return None
    budget = min(max_input, desired)-last_input-350
    if budget < 200:
        return None
    archive, _ = long_input("agent", 45110+index*100+cycle, budget//30, 0)
    # Only attach the records. The benchmark question belongs to the direct agent test.
    records = archive.split("\n\n")[:-2]
    lo, hi = 0, len(records)
    while lo < hi:
        mid = (lo+hi+1)//2
        if len(tokenize(port, "\n\n".join(records[:mid]))) <= budget:
            lo = mid
        else:
            hi = mid-1
    return "\n\n".join(records[:lo])


def control_set(call, sessions, folder, phase):
    controls = []
    for number in range(5):
        name = f"{phase}-control-{number}"
        row, text = call(sessions/(name+".jsonl"), folder/name, "Reply with exactly Q4_OK.")
        q.require("Q4_OK" in text, f"Контроль Pi {phase} не прошёл")
        controls.append(row)
    return controls


def check_dashboard(folder, port, control):
    with dashboard.serve_dashboard(folder, port, None, open_browser=False) as url:
        dash_port = urlsplit(url).port
        profile = q.request(dash_port, "/profile")
        deadline = q.CLOCK()+12
        while True:
            status = q.request(dash_port, "/status")
            if status["history"] and status["moe"] and status["gpu"]:
                break
            q.require(q.CLOCK() < deadline, "Панель не получила данные завершённых запросов")
            time.sleep(.25)
    last = status["history"][0]
    metrics = control["after"]["metrics"]
    checks = dict(dynamic=profile.get("dynamic") is True,
                  decode=last["decode"]["tokens"] == control["output"],
                  prefill=bool(last["prefill"]) and last["prefill"]["tokens"] == control["delta"]["prompt_tokens_total"],
                  moe=all(status["moe"].get(k) == metrics[f"moe_cache_{k}_total"]
                          for k in ("hits", "misses", "uploaded_bytes")),
                  gpu=status["gpu"]["total"] == control["gpu"]["total"])
    e8.atomic(folder/"dashboard.json", dict(checks=checks, profile=profile, status=status))
    return checks


def run_session(out, plan, cfg, target, index, pi, deadline):
    e8.observe(out, plan)
    load = f"pi-{index}-{e8.stamp()}"
    folder = out/"loads"/load
    cwd = out/"pi-fixture"
    cwd.mkdir(exist_ok=True)
    own_dir = out/"pi-agent"/load
    own_dir.parent.mkdir(exist_ok=True)
    with q.server(folder, e8.EXE, q.MODEL, cfg, router_child=False, audit=e8.audit,
                  idle_metrics=lambda port: e8.idle(port, cfg.depth), min_loaded_free=plan["loaded_stop_mib"]) as (port, meta):
        ctx = meta["actual"]["ctx"]
        env, system = configure(own_dir, port, ctx)
        call = lambda session, folder, text, **kw: drive(pi, port, cwd, env, system, session, folder,
                                                         text, cfg.depth, **kw)
        start = q.CLOCK()
        before = control_set(call, own_dir/"sessions", folder, "before")
        dashboard_checks = check_dashboard(folder, port, before[-1])
        admission, output = call(own_dir/"sessions"/"admission.jsonl", folder/"file-admission",
                                 "Return JSON with the attached numeric marker", archive="The marker is 871391.")
        q.require("871391" in output, "Pi не прочитал файл @archive.txt")
        _, remembered = call(own_dir/"sessions"/"admission.jsonl", folder/"history-admission",
                             "Return the previously attached numeric marker again")
        q.require("871391" in remembered, "Pi не восстановил историю из файла сессии")
        turns = []
        session = own_dir/"sessions"/"timed.jsonl"
        max_input = ctx-4096-plan["history_reserve"]
        active_start = q.CLOCK()
        paused_s = 0
        cycle = 0
        while cycle < 5 or q.CLOCK()-active_start < 3600:
            scheduled = active_start+cycle*180
            pause_start = q.CLOCK()
            while q.CLOCK() < scheduled:
                q.require(q.CLOCK() < deadline, "Срок сессии Pi исчерпан")
                time.sleep(max(0, min(30, scheduled-q.CLOCK())))
            paused_s += q.CLOCK()-pause_start
            for offset, (prompt, expected) in enumerate(tasks(cycle)):
                q.require(q.CLOCK() < deadline, "Срок сессии Pi исчерпан")
                archive = None
                last_input = turns[-1]["input"] if turns else before[-1]["input"]
                if offset == 0:
                    archive = archive_for_turn(port, index, cycle, target, last_input, max_input)
                number = len(turns)+1
                row, output = call(session, folder/f"turn-{number:03d}", prompt, archive=archive)
                q.require(row["input"] <= max_input, "История Pi достигла предела слота")
                try:
                    value = json.loads(output)
                    if isinstance(value, dict) and set(value) == {"expression"}:
                        value["expression"] = re.sub(r"\s+", "", str(value["expression"]))
                        expected = {"expression": "capacity-booked"}
                    ok = value == expected
                except ValueError:
                    ok = False
                row.update(turn=number, cycle=cycle, correct=ok, target=target)
                q.append(folder/"turns.jsonl", row)
                turns.append(row)
            cycle += 1
        session_s = q.CLOCK()-active_start
        after = control_set(call, own_dir/"sessions", folder, "after")
    release_deadline = q.CLOCK()+30
    while meta["pid"] in q.server_pids() and q.CLOCK() < release_deadline:
        time.sleep(.5)
    released = meta["pid"] not in q.server_pids()
    q.require(released, "После Pi остался сервер")
    result = dict(load=load, target=target, turns=len(turns), session_s=session_s,
                  active_s=sum(r["total_s"] for r in turns), total_s=q.CLOCK()-start,
                  max_input=max(r["input"] for r in turns), correct=sum(r["correct"] for r in turns),
                  paused_s=paused_s, correct_per_hour=3600*sum(r["correct"] for r in turns)/session_s,
                  control_decode_before=median(r["decode"] for r in before),
                  control_decode_after=median(r["decode"] for r in after),
                  before=before[-1], after=after[-1], dashboard=dashboard_checks,
                  compactions=turns[-1]["after_session"]["compactions"],
                  exit=meta["exit"], released=released, gpu_before=meta["before"], gpu_after=q.gpu())
    e8.atomic(folder/"session-result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True, type=Path)
    parser.add_argument("--hours", type=float, default=6)
    args = parser.parse_args()
    out = args.resume.resolve()
    plan = e8.read(out/"plan.json")
    decision = e8.read(out/"decision.json")
    cfg = PiConfig(**dict(decision["pi_config"], reuse=True))
    e8.verify_series(out, e8.read(out/"manifest.json"))
    pi = shutil.which("pi.cmd")
    q.require(pi, "Pi не найден")
    deadline = q.CLOCK()+args.hours*3600
    with e8.project_lock():
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            for index, target in enumerate((16384, 65536, 98304), 1):
                path = out/f"pi-{index}.json"
                if not path.exists():
                    q.require(q.CLOCK()+3900 < deadline, "Недостаточно времени для сессии Pi")
                    result = run_session(out, plan, cfg, target, index, pi, deadline)
                    e8.atomic(path, result)
                    q.say(f"Pi {index}: {result['turns']} ходов, вход до {result['max_input']} токенов")
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
