"""Run and resume open Qwen4 E8 benchmark blocks on the local RTX 3060."""
import argparse
import ctypes
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from uuid import uuid4

import qwen4_expert_cache as q
from qwen4_e8_inputs import calibrate, identify
from qwen4_pilot import utc, verify_build, TARGET
from start_qwen4_pi import project_lock


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "specialization/e8.json"
EXE = q.BIN / "llama-server.exe"
GIB = 1 << 30
SPEC = "spec_decode_num_"
STAGES = ("baseline", "context", "cache", "ubatch", "mtp", "reuse", "confirm", "pi")
SOURCES = (
    "45_Qwen4_E8_context_cache_MTP_Pi_test_plan.md", "specialization/protocol.md",
    "specialization/closed.json", "qwen4_e8.py", "qwen4_e8_inputs.py",
    "qwen4_expert_cache.py", "qwen4_pilot.py", "start_qwen4_pi.py",
)


@dataclass(frozen=True)
class Config(q.Config):
    depth: int = 0
    reuse: bool = False

    def argv(self, model, port):
        argv = super().argv(model, port)
        if self.depth:
            i = argv.index("--spec-type")
            argv[i:i+2] = [
                "--spec-type", "draft-mtp", "--spec-draft-n-max", str(self.depth),
                "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "0",
                "--spec-draft-sampling", "greedy", "--spec-draft-backend-sampling",
            ]
        if self.reuse:
            argv[argv.index("--no-cache-prompt")] = "--cache-prompt"
        return argv


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def atomic(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    q.save(temp, data)
    temp.replace(path)


def rows(path):
    if path.exists():
        lines = path.read_bytes().splitlines(keepends=True)
        for i, line in enumerate(lines):
            if i == len(lines) - 1 and not line.endswith(b"\n"):
                break
            yield json.loads(line)


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def job(kind, limit, target=None, seed=None, fixed=False):
    return dict(kind=kind, limit=limit, target=target, seed=seed, fixed=fixed)


def input_id(item):
    return "-".join(str(item[k]) for k in ("kind", "target", "seed"))


def schedule(plan, baseline_pairs=1):
    tasks = [job("project", 300), job("short0", 300), job("agent8", 192)]
    stock = Config(5120)

    def block(stage, suffix, variants, tasks, **attrs):
        return dict(stage=stage, id=f"{stage}-{suffix}", jobs=tasks, **attrs,
                    variants=[dict(name=name, config=vars(cfg), argv=cfg.argv(q.MODEL, "<port>"))
                              for name, cfg in variants])

    result = []
    for n in range(baseline_pairs):
        variants = [("0", Config(0)), ("5120", stock)]
        result.append(block("baseline", n + 1, variants if n % 2 == 0 else variants[::-1], tasks))
    points = plan["contexts"]
    order = list(range(len(points)))
    permuted = random.Random(plan["corpus_seeds"][-1]).sample(order, len(order))
    for round_no, (seed, indices) in enumerate(zip(plan["corpus_seeds"], (order, order[::-1], permuted)), 1):
        for i in indices:
            target, ctx = points[i]
            ident = f"code-r{round_no}-{target}-c{ctx}"
            result.append(block("context", ident, [("5120", replace(stock, ctx=ctx))],
                                [job("code", 300, target, seed, fixed=True)], round=round_no))
    for round_no, seed in enumerate(plan["corpus_seeds"], 1):
        for i in (0, 3, 5, 7):
            target, ctx = points[i]
            result.append(block("context", f"lookup-r{round_no}-{target}-c{ctx}",
                                [("5120", replace(stock, ctx=ctx))],
                                [job("lookup", 128, target, seed)], round=round_no))
    for n in range(1, 6):
        variants = [("0", Config(0)), ("5120", stock)]
        result.append(block("baseline", f"diagnostic-{n}", variants if n % 2 else variants[::-1], tasks,
                            diagnostic=True))
    return result


def idle(port, depth):
    end = q.CLOCK() + 15
    while True:
        slots = q.request(port, "/slots")
        q.require(len(slots) == 1, "Сервер должен иметь один слот")
        raw = q.request(port, "/metrics")
        vals = parse_metrics(raw)
        if slots[0].get("is_processing") is False and vals["requests_processing"] == vals["requests_deferred"] == 0:
            break
        q.require(q.CLOCK() < end, "Слот не освободился")
        time.sleep(.15)
    q.require(slots[0].get("speculative") is bool(depth), "Спекуляция в слоте не совпала с конфигурацией")
    return dict(slots=slots, metrics=vals)


def parse_metrics(raw):
    return {k: float(v) for k, v in re.findall(r"^llamacpp:(\w+(?:\{[^}]+\})?)\s+(\S+)", raw, re.M)}


def draft_evidence(log, depth):
    settings = re.findall(r"n_max=(\d+), n_min=0, p_min=0\.00, .*?backend_sampling=1", log)
    kv = re.findall(r"K \((\w+)\):.*?V \((\w+)\):", log)
    sizes = re.findall(r"CUDA0 KV buffer size\s*=\s*([\d.]+) MiB", log)
    q.require("adding speculative implementation 'draft-mtp'" in log and
              "speculative decoding context initialized" in log and settings == [str(depth)],
              "Не подтверждены тип и глубина MTP")
    q.require(len(sizes) == len(kv) == 2 and set(kv) == {("f16", "f16")}, "Изменился Draft KV")
    return dict(depth=depth, kv=kv, gpu_kv_mib=list(map(float, sizes)))


def audit(log, props, cfg):
    contexts = re.split(r"(?=\bllama_context: n_ctx\s*=)", log)
    # For MTP, the first context is the target. Draft buffers follow its context.
    main = log if not cfg.depth else "".join(contexts[:2])
    expected_ub = cfg.ub
    if not cfg.manual:
        expected_ub = int(re.findall(r"\bn_ubatch\s*=\s*(\d+)", main)[-1])
    if cfg.depth:
        q.require(len(contexts) == 3 and "creating MTP draft context" in main,
                  "Не удалось разделить контексты MTP")
        # The shared manual placement check is specific to Off. Check MTP placement here.
        actual = q.evidence(main, props, replace(cfg, ub=expected_ub, manual=False))
        actual["draft"] = draft_evidence(contexts[2], cfg.depth)
        if cfg.manual:
            q.require(actual["layers"] == "42/42" and abs(actual["gpu_mib"]-2362.70) < 1
                      and "1 NextN/MTP layers with 528.00 MiB of host experts excluded" in main,
                      "Изменилось размещение встроенной MTP")
    else:
        actual = q.evidence(main, props, replace(cfg, ub=expected_ub))
    expected_template = TARGET["sha256"]["tokenizer.chat_template"]
    template = props["chat_template"]
    q.require(expected_template in (q.digest(template), q.digest(template+"\n")), "Сменился шаблон чата")
    q.require("n_threads = 6 (n_threads_batch = 6)" in log, "Сменилось число потоков")
    actual["buffers"] = [line for line in log.splitlines() if "buffer size" in line or "materialize_mapped:" in line]
    actual["draft_context_log"] = "".join(contexts[2:]).splitlines() if cfg.depth else []
    if cfg.manual and cfg.cache == 5120:
        q.require(actual["cache_mib"] == 5114.12 and actual["device_lookup"] == ["16", "8", "16"] and
                  actual["groups"] == [("16", "q5_K", "1026"), ("8", "q6_K", "512"), ("16", "q6_K", "1026")] and
                  "20400.00 MiB of host experts" in log and not actual["direct_io"],
                  f"Сменилась геометрия кэша 5120: {actual['groups']}")
    return actual


def rate(num, den):
    return num / den if den else None


def verify_request(item, cfg, identity, usage, timing, delta, finish):
    n = usage["completion_tokens"]
    cached = timing["cache_n"]
    q.require(0 < n <= item["limit"] and n == timing["predicted_n"] == delta["tokens_predicted_total"]
              and timing["predicted_ms"] > 0 and timing["predicted_per_second"] > 0,
              "Счётчики декода")
    q.require((finish == "length") == (n == item["limit"]) or finish == "stop", "Счётчик лимита ответа")
    q.require(identity["input"] == usage["prompt_tokens"] == timing["prompt_n"] + cached and
              delta["prompt_tokens_cached_total"] == cached and (cfg.reuse or cached == 0), "Счётчики входа и KV")
    draft, accepted, drafts = (delta.get(SPEC + k + "_total", 0)
                               for k in ("draft_tokens", "accepted_tokens", "drafts"))
    q.require(0 <= accepted <= draft and (drafts > 0 and draft > 0 if cfg.depth else draft == accepted == drafts == 0),
              "Счётчики MTP не подтвердили выбранный режим")
    return dict(output=n, cached=cached, draft=draft, accepted=accepted, drafts=drafts,
                acceptance=rate(accepted, draft), accepted_per_draft=rate(accepted, drafts),
                output_per_draft=rate(n, drafts))


def grade(item, expected, output, finish):
    kind = item["kind"]
    if kind == "lookup":
        try:
            success = json.loads(output) == expected
        except ValueError:
            success = False
        return dict(success=success, method="strict_json")
    if kind == "copy":
        match = expected.startswith(output.rstrip()) if finish == "length" else output.rstrip() == expected
        return dict(success=match if finish == "stop" else None, prefix=match, method="source_text")
    if kind == "agent8":
        return dict(success=bool(re.match(r"^[\s*#]*B\b", output)), method="choice")
    if kind == "project":
        return dict(success=None, metric_names=all("llamacpp:moe_cache_"+k+"_total" in output
                    for k in ("hits", "misses", "uploaded_bytes")), method="metric_names")
    return dict(success=None, method="review_pending")


def collect(port, folder, item, corpus, cfg, plan, ctx, timeout):
    folder.mkdir()
    t0 = q.CLOCK()
    messages = corpus["messages"]
    identity = identify(port, messages)
    q.require(identity == corpus["identity"], "Изменился замороженный ввод")
    need = identity["input"] + item["limit"] + plan["history_reserve"] + cfg.depth
    q.require(need <= ctx, f"Запрос требует {need} позиций, слот {ctx}")
    request = dict(model="q4lab", messages=messages, max_tokens=item["limit"], stream=True,
                   temperature=0, seed=plan["decoder_seed"], cache_prompt=cfg.reuse,
                   stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False})
    q.save(folder/"body.json", request)
    before = idle(port, cfg.depth)
    q.save(folder/"before.json", before)
    preparation = q.CLOCK()-t0
    with (folder/"stream.sse").open("xb") as raw:
        output, usage, timing, finish, first, last, elapsed = q.stream_chat(
            port, request, sse_log=raw, timeout=timeout, deadline=q.CLOCK()+timeout)
    (folder/"response.txt").write_bytes(output.encode())
    after = idle(port, cfg.depth)
    q.save(folder/"after.json", after)
    delta = {k: v-before["metrics"].get(k, 0) for k, v in after["metrics"].items() if "_total" in k}
    result = dict(item, **identity, finish=finish, ttft_s=first, last_s=last, total_s=elapsed, usage=usage,
                  preparation_s=preparation, timings=timing, delta=delta, response_sha=q.digest(output),
                  stream_sha=q.sha(folder/"stream.sse"), technical_length=usage.get("completion_tokens") == item["limit"])
    q.save(folder/"request.json", result)
    q.require(all(v >= 0 for v in delta.values()), "Сброс счётчика")
    result.update(verify_request(item, cfg, identity, usage, timing, delta, finish))
    hits = delta["moe_cache_hits_total"]
    misses = delta["moe_cache_misses_total"]
    if cfg.cache != "auto":
        q.require(bool(hits+misses) == bool(cfg.cache), "Нет подтверждения режима MoE")
    hits = timing.get("moe_cache_hits", hits)
    misses = timing.get("moe_cache_misses", misses)
    result.update(decode=timing["predicted_per_second"], prefill=timing["prompt_per_second"],
                  prefill_s=timing["prompt_ms"]/1000, decode_s=timing["predicted_ms"]/1000,
                  sse_decode=rate(result["output"]-1, last-first) if last > first else None,
                  hit_rate=rate(hits, hits+misses), uploaded_mib=delta["moe_cache_uploaded_bytes_total"]/q.MIB)
    q.save(folder/"request.json", result)
    return result, grade(item, corpus["expected"], output, finish)


def resources(out, plan):
    gpu, ram = q.gpu(), q.ram()
    pids = sorted(q.server_pids())
    free = shutil.disk_usage(out).free
    q.append(out/"background.jsonl", dict(utc=utc(), gpu=gpu, ram=ram, server_pids=pids, disk_free=free))
    q.require(not pids, f"Занят llama-server: {pids}")
    q.require(gpu["free"] >= plan["vram_min_mib"] and ram["available"] >= plan["ram_min_mib"] and
              ram["commit_free"] >= plan["commit_min_mib"], f"Недостаточно ресурсов: GPU {gpu}, RAM {ram}")
    q.require(free >= plan["disk_reserve_gib"]*GIB + 128*q.MIB, "Недостаточно свободного диска")


def observe(out, plan):
    until = q.CLOCK()+plan["background_seconds"]
    while True:
        resources(out, plan)
        if q.CLOCK() >= until:
            return
        time.sleep(2)


def signature(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


def preflight():
    cached = ROOT/"results/e8-preflight/build.json"
    if cached.exists():
        info = read(cached)
        if all(signature(Path(r["path"])) == [r["size"], r["mtime"]]
               for r in info["files"] if not r["path"].endswith("qwen4_expert_cache.py")):
            info["files"] = [r for r in info["files"] if not r["path"].endswith("qwen4_expert_cache.py")]
            verify_build(info)
            return info
    info = q.preflight(q.MODEL, True)
    verify_build(info)
    return info


def create_series(out, plan_file, plan):
    build = preflight()
    out.mkdir(parents=True)
    (out/"sources").mkdir()
    (out/"loads").mkdir()
    files = {}
    for name in (*SOURCES,):
        path = ROOT/name
        shutil.copyfile(path, out/"sources"/path.name)
        files[name] = q.sha(path)
    shutil.copyfile(plan_file, out/"plan.json")
    for flag, value in build["versions"].items():
        (out/"sources"/f"{flag[2:]}.txt").write_text(value, encoding="utf8")
    gpu = q.gpu()
    binary_signature = {item["path"]: [item["size"], item["mtime"]] for item in build["files"]
                        if Path(item["path"]).suffix != ".py"}
    atomic(out/"manifest.json", dict(utc=utc(), build=build, files=files, gpu=gpu,
           plan_sha=q.sha(out/"plan.json"), binary_signature=binary_signature,
           tokenizer={k: v for k, v in TARGET["sha256"].items() if k.startswith("tokenizer.")},
           git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    atomic(out/"schedule.json", schedule(plan))


def verify_series(out, manifest):
    gpu = q.gpu()
    for key in ("uuid", "driver"):
        q.require(gpu[key] == manifest["gpu"][key], f"Изменился GPU: {key}")
    for name, expected in manifest["binary_signature"].items():
        q.require(signature(Path(name)) == expected, f"Изменён файл: {name}")
    q.require(q.sha(out/"plan.json") == manifest["plan_sha"], "Изменён план серии")
    for name, expected in manifest["files"].items():
        q.require(q.sha(out/"sources"/Path(name).name) == expected, f"Повреждён снимок {name}")
        q.require(q.sha(ROOT/name) == expected, f"Изменён {name}, требуется новая серия")


def open_server(out, name, cfg, plan):
    resources(out, plan)
    return q.server(out/"loads"/name, EXE, q.MODEL, cfg, audit=audit,
                    idle_metrics=lambda port: idle(port, cfg.depth),
                    min_loaded_free=plan["loaded_stop_mib"])


def calibrate_series(out, plan, blocks):
    required = {input_id(item): item for block in blocks for item in block["jobs"]}
    existing = {r["id"]: r for r in rows(out/"corpus.jsonl")}
    missing = {key: item for key, item in required.items() if key not in existing}
    if not missing:
        return existing
    observe(out, plan)
    ident = "calibration-"+stamp()
    with open_server(out, ident, Config(5120), plan) as (port, meta):
        for key, item in missing.items():
            start = q.CLOCK()
            row = calibrate(port, item, 0 if item["target"] == 120000 else plan["input_tolerance"])
            row.update(id=key, calibration_s=q.CLOCK()-start)
            existing[key] = row
            q.append(out/"corpus.jsonl", row)
            q.say(f"Калибровка {key}: {row['identity']['input']} токенов")
        probe = job("project", 8)
        result, _ = collect(port, out/"loads"/ident/"probe", probe, existing[input_id(probe)],
                            Config(5120), plan, meta["actual"]["ctx"], 600)
    atomic(out/"calibration.json", dict(load=ident, count=len(existing), short_probe=result,
                                       disk_bytes=sum(p.stat().st_size for p in (out/"loads"/ident).rglob("*")
                                                      if p.is_file()), corpus_sha=q.sha(out/"corpus.jsonl")))
    return existing


def event(out, file, **fields):
    q.append(out/file, dict(utc=utc(), **fields))


def run_block(out, block, plan, manifest, corpus, prior):
    block_id = block["id"]
    attempt = uuid4().hex
    common = dict(block=block_id, stage=block["stage"], attempt=attempt, parent=prior)
    event(out, "blocks.jsonl", **common, state="running")
    variants = []
    try:
        observe(out, plan)
        for i, variant in enumerate(block["variants"], 1):
            verify_series(out, manifest)
            cfg = Config(**variant["config"])
            load = f"{block_id}-{i}-{attempt[:12]}"
            fields = dict(common, load=load, variant=variant["name"], order=i)
            event(out, "attempts.jsonl", **fields, state="planned", argv=variant["argv"])
            records = []
            started = q.CLOCK()
            event(out, "attempts.jsonl", **fields, state="running")
            try:
                with open_server(out, load, cfg, plan) as (port, meta):
                    q.require(q.request(port, "/v1/models")["data"][0]["id"] == "q4lab", "Изменилась модель API")
                    for j, item in enumerate(block["jobs"], 1):
                        timeout = 3600 if item["target"] else 600
                        row, quality = collect(port, out/"loads"/load/f"request-{j}", item, corpus[input_id(item)],
                                               cfg, plan, meta["actual"]["ctx"], timeout)
                        event(out, "metrics.jsonl", **fields, request=j, **row)
                        event(out, "quality.jsonl", **fields, request=j, **quality)
                        records.append(row)
                        q.say(f"{load} · {row['input']} → {row['output']}, {row['decode']:.2f} ток/с, "
                              f"TTFT {row['ttft_s']:.2f} с")
                    session_s = q.CLOCK()-started
                event(out, "attempts.jsonl", **fields, state="closed", seconds=q.CLOCK()-started, exit=meta["exit"])
                samples = rows(out/"loads"/load/"resources.jsonl")
                minimum = min([meta["loaded"]["free"]] + [r["free"] for r in samples if "free" in r])
                event(out, "attempts.jsonl", **fields, state="verified", reserve_mib=minimum)
                variants.append(dict(load=load, name=variant["name"], session_s=session_s,
                                     load_s=meta["load_s"], close_s=meta["close_s"], min_free_mib=minimum,
                                     memory_admitted=minimum >= plan["loaded_reserve_mib"],
                                     fixed_length=all(not r["fixed"] or r["technical_length"] for r in records)))
            except Exception as error:
                event(out, "attempts.jsonl", **fields, state="excluded", reason=str(error))
                raise
        for variant in variants:
            event(out, "attempts.jsonl", **common, load=variant["load"], variant=variant["name"], state="accepted")
        event(out, "blocks.jsonl", **common, state="accepted", variants=variants)
    except BaseException as error:
        event(out, "blocks.jsonl", **common, state="excluded", reason=str(error) or type(error).__name__)
        raise


def baseline_admitted(out, plan):
    records = list(rows(out/"metrics.jsonl"))
    blocks = {r["block"]: r for r in rows(out/"blocks.jsonl") if r["state"] == "accepted"}
    if "baseline-1" not in blocks:
        return False
    pair = blocks["baseline-1"]
    historical = {"project": (16.51, 38.72), "short0": (18.02, 45.44), "agent8": (18.44, 40.79)}
    current = [r for r in records if r["attempt"] == pair["attempt"]]
    ok = len(current) == 6 and all(
        abs(r["decode"]/historical[r["kind"]][r["variant"] == "5120"]-1) <= plan["baseline_tolerance"]
        for r in current)
    atomic(out/"baseline.json", dict(admitted=ok, history=historical, current=current,
                                    tolerance=plan["baseline_tolerance"]))
    return ok


def forecast(block, out):
    known = [r for r in rows(out/"metrics.jsonl") if r["input"] >= 8000]
    prefill = min((r["prefill"] for r in known if r["prefill"] > 0), default=100)
    decode = min((r["decode"] for r in known), default=15)
    load = max((v["load_s"] for r in rows(out/"blocks.jsonl") if r["state"] == "accepted"
                for v in r["variants"]), default=180)
    return len(block["variants"])*(load+30+sum(
        (r["target"] or 500)/prefill+r["limit"]/decode for r in block["jobs"]))*1.3 + 30


def run(out, stage, hours, plan):
    blocks = read(out/"schedule.json")
    manifest = read(out/"manifest.json")
    verify_series(out, manifest)
    deadline = q.CLOCK()+hours*3600
    q.require(stage in ("baseline", "context"), f"Этап {stage} ожидает завершения зависимостей и решения отбора")
    if stage == "context":
        q.require(read(out/"baseline.json")["admitted"], "Короткая опорная пара не допущена")
    with project_lock():
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            corpus = calibrate_series(out, plan, blocks)
            previous = {r["block"]: r for r in rows(out/"blocks.jsonl")}
            selected = [b for b in blocks if b["stage"] == stage and not b.get("diagnostic")]
            for block in selected:
                last = previous.get(block["id"], {})
                if last.get("state") == "accepted":
                    continue
                if q.CLOCK()+forecast(block, out) > deadline:
                    q.say(f"Окно исчерпано до блока {block['id']}")
                    return 2
                run_block(out, block, plan, manifest, corpus, last.get("attempt"))
            if stage == "baseline" and not baseline_admitted(out, plan):
                q.say("Отклонение от E6, требуется отдельный контроль пяти пар")
                return 2
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--resume", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--stage", choices=STAGES)
    parser.add_argument("--hours", type=float, default=3)
    args = parser.parse_args()
    plan_file = args.resume/"plan.json" if args.resume else args.plan
    plan = read(plan_file)
    if args.dry_run:
        blocks = [b for b in schedule(plan) if not b.get("diagnostic")]
        print(json.dumps(dict(loads=sum(len(b["variants"]) for b in blocks),
                              requests=sum(len(b["variants"])*len(b["jobs"]) for b in blocks),
                              schedule=blocks, plan=plan), ensure_ascii=False, indent=2))
        return 0
    if args.check:
        info = q.preflight(q.MODEL, False)
        out = ROOT/"results/e8-preflight"
        out.mkdir(parents=True, exist_ok=True)
        resources(out, plan)
        print(info["versions"]["--version"])
        return 0
    q.require(args.hours > 0, "--hours должен быть положительным")
    out = (args.resume or ROOT/"results"/("qwen4_e8_"+stamp())).resolve()
    q.say(str(out))
    if not args.resume:
        create_series(out, plan_file, plan)
    return run(out, args.stage, args.hours, plan)


if __name__ == "__main__":
    raise SystemExit(main())
