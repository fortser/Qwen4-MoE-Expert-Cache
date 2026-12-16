"""E2 technical pilot. One isolated R1 process per attempt."""
import argparse
import gzip
import json
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import qwen4_expert_cache as q
import qwen4_specialization as study
from qwen4_expert_cache import require, save, append, sha, digest
from qwen4_specialization import read_json, STUDY

PLAN = read_json(STUDY / "manifest.json")
PILOT = PLAN["pilot"]
TARGET = PLAN["target"]
GIB = 1 << 30
CONTROL = "Reply with exactly the single word Paris. Do not add punctuation, commentary or formatting."


def utc():
    return datetime.now(timezone.utc).isoformat()


def disk_bytes(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def check_resources(out, started):
    gpu, ram = q.gpu(), q.ram()
    free = shutil.disk_usage(out).free
    used = disk_bytes(out)
    append(out / "background.jsonl", dict(utc=utc(), gpu=gpu, ram=ram, disk_free=free, used=used))
    minimum = PILOT["min_free_mib"]
    require(gpu["free"] >= minimum["vram"] and ram["available"] >= minimum["ram"]
            and ram["commit_free"] >= minimum["commit"], "Недостаточно памяти для R1")
    require(not q.server_pids(), "Обнаружен другой llama-server")
    require(free >= PILOT["reserve_gib"] * GIB + 64*q.MIB
            and used + 64*q.MIB <= PILOT["max_gib"] * GIB, "Недостаточно места для попытки")
    require(time.time() - started < PILOT["max_hours"] * 3600, "Время пилота исчерпано")


def verify_build(info):
    expected = TARGET["sha256"]
    require("build 13171, commit cf15641df" in info["versions"]["--version"], "Ревизия движка")
    files = {Path(f["path"]).name: f["sha"] for f in info["files"]}
    for path in (q.ROOT/"src/llama-moe-cache.cpp", q.ROOT/"scripts/moe-cache-tune.py"):
        files[path.name] = sha(path)
    for name, value in expected.items():
        if not name.startswith("tokenizer."):
            require(files.get(name) == value, f"Другая версия {name}")
    for item in info["files"]:
        path = Path(item["path"])
        stat = path.stat()
        require((stat.st_size, stat.st_mtime_ns) == (item["size"], item["mtime"]), f"Изменён {path.name}")


def verify_server(folder, meta):
    actual = meta["actual"]
    template = read_json(folder/"props.json")["chat_template"]
    require(TARGET["sha256"]["tokenizer.chat_template"] in (digest(template), digest(template+"\n")),
            "Шаблон отличается от GGUF")
    require(actual["ctx"] == TARGET["expected_context"] and not actual["device_lookup"]
            and not actual["direct_io"] and all(meta["env"].get(k) == v for k,v in TARGET["env"].items()),
            "Изменились параметры R1")
    require([(int(n), int(slots)) for n, _, slots in actual["groups"]] ==
            list(zip([16, 8, 16], PLAN["code0"]["trace_slots"])), "Изменились банки MoE")


def collect(port, folder, prompt, limit):
    body = dict(messages=[dict(role="user", content=prompt)], chat_template_kwargs=dict(enable_thinking=False))
    rendered = q.request(port, "/apply-template", body)["prompt"]
    tokens = q.request(port, "/tokenize", dict(content=rendered, add_special=True, parse_special=True))["tokens"]
    save(folder/"input.json", dict(prompt=prompt, rendered=rendered, tokens=tokens, limit=limit))
    before = q.metrics(port)
    start = utc()
    with (folder/"stream.sse").open("xb") as stream:
        output, usage, timing, reason, first, last, elapsed = q.stream(port, prompt, limit, sse_log=stream)
    (folder/"response.txt").write_bytes(output.encode())
    after = q.metrics(port)
    delta = {k:after[k]-v for k,v in before.items() if k.endswith("_total")}
    n = usage["completion_tokens"]
    row = dict(utc=start, prompt_sha256=digest(prompt), rendered_sha256=digest(rendered),
               response_sha256=digest(output), input=usage["prompt_tokens"], output=n, finish=reason,
               limit=limit, ttft_s=first, total_s=elapsed, prefill_s=timing["prompt_ms"]/1000,
               decode_s=timing["predicted_ms"]/1000, timings=timing, delta=delta)
    save(folder/"request.json", row)
    require(0 < n <= limit and n == timing["predicted_n"] == delta["tokens_predicted_total"]
            and delta["spec_decode_num_draft_tokens_total"] == 0, "Счётчики декода")
    require(len(tokens) == row["input"] == timing["prompt_n"] and
            timing["cache_n"] == delta["prompt_tokens_cached_total"] == 0, "Счётчики входа и KV")
    require(delta["moe_cache_hits_total"] + delta["moe_cache_misses_total"] > 0, "Кэш не используется")
    require(reason == "stop" or n == limit, "Недостаточно токенов")
    return row


def prompt_blocks(log, n):
    # cf15641df only calls write_trace for slot lookups (at most 32 tokens).
    offsets = [int(v) for v in re.findall(r"cached n_tokens = (\d+), memory_seq_rm", log)]
    require(offsets and offsets[0] == 0, "Нет начала префилла")
    widths = [b-a for a,b in zip(offsets, offsets[1:]+[n])]
    require(min(widths) > 0, "Неверные контрольные точки префилла")
    large = [int(v) for v in re.findall(r"large batches: (\d+) ubatches", log)]
    require(sum(w > 32 for w in widths) == sum(large), "Счётчик больших микробатчей")
    return widths


def decode(trace, empty_records, row, widths):
    n = row["input"]
    require(1 < n <= TARGET["batch"] and widths and max(widths) <= TARGET["ubatch"],
            "Префилл выходит за проверенные границы батча или микробатча")
    start = len(empty_records)
    require(trace.records[:start] == empty_records, "Изменились служебные проходы")
    require(sum(widths) == n and min(widths) > 0, "Неверная длина префилла")
    for width in widths:
        if width > 32:
            continue
        block = trace.records[start:start+39]
        require(len(block) == 39, "Усечённый префилл")
        require(all(layer == i and len(ids) == 8*width
                                        for i, (layer, ids) in enumerate(block)), "Неверный блок префилла")
        start += 39
    require(start < len(trace.records) and trace.records[start][0] == 39
            and len(trace.records[start][1]) == 8, "Нет выхода префилла")
    return study.decode_window(trace, start_record=start+1, generated=row["output"])


def verify_trace(folder, empty, row):
    path = folder/"routing.mct"
    trace = study.parse_mct(path.read_bytes())
    require(trace.version == "MCT1" and trace.expert_bytes == PLAN["code0"]["expert_bytes"]
            and trace.layers == {i:(0 if i < 16 else 1 if i < 24 else 2, i) for i in range(40)},
            "Геометрия трассы")
    if row is None:
        require(trace.records, "Нет контрольных проходов")
        records = []
        widths = []
    else:
        widths = prompt_blocks((folder/"engine.log").read_text(encoding="utf8", errors="replace"), row["input"])
        records = decode(trace, empty, row, widths)
    summary = dict(sha256=sha(path), size=path.stat().st_size, version=trace.version, layers=trace.layers,
                   expert_bytes=trace.expert_bytes, records=len(trace.records), closed=True,
                   start_record=len(trace.records)-len(records) if row else None, steps=len(records)//40,
                   boundary="empty + logged checkpoints + layer 39" if row else "empty",
                   prefill_blocks=widths, prefill_untraced=[w for w in widths if w > 32],
                   routing_sha256=digest(json.dumps(records)), unique_pairs=len(study.frequencies(records)),
                   input=row["input"] if row else 0, output=row["output"] if row else 0,
                   finish=row["finish"] if row else "no_request")
    save(folder/"routing.json", summary)
    return summary, records


def run_one(out, ident, job, empty, parent=None):
    folder = out/"traces"/ident
    cfg = q.Config(TARGET["cache_mib"])
    begin = time.monotonic()
    key = dict(run_id=out.name, load_id=ident, request_id=ident if job["prompt"] else None,
               family_id=job["family_id"], variant_id=job["variant_id"], mode="R1", parent_id=parent)
    argv = None

    def state(status, reason=None):
        append(out/"attempts.jsonl", dict(**key, state=status, utc=utc(), elapsed_s=time.monotonic()-begin,
                                         argv=argv, reason=reason))

    state("planned")
    state("running")
    try:
        with q.server(folder, q.BIN/"llama-server.exe", q.MODEL, cfg, trace=True) as (port, meta):
            argv = meta["argv"]
            verify_server(folder, meta)
            row = collect(port, folder, job["prompt"], job["limit"]) if job["prompt"] else None
            closing = time.monotonic()
        closed = time.monotonic()
        state("closed")
        summary, records = verify_trace(folder, empty, row)
        if job["variant_id"] in ("one_token", "early_eos"):
            require(row["finish"] == ("length" if job["limit"] == 1 else "stop"), "Причина остановки")
            require(job["limit"] == 1 or row["output"] < job["limit"], "Нет раннего EOS")
        state("verified")
        metrics = dict(**key, **(row or {}), load_s=meta["load_s"], close_s=closed-closing,
                       verify_s=time.monotonic()-closed, peak_mib=meta.get("peak_mib"),
                       min_ram_mib=meta.get("min_ram_mib"), trace_bytes=summary["size"],
                       steps=summary["steps"], routing_sha256=summary["routing_sha256"])
        if job["family_id"] != "control":
            write_events(out, key, records, summary["start_record"])
            append(out/"quality.jsonl", dict(**key, rubric=job["rubric"], finish=row["finish"],
                                            result=None, reason="Technical pilot, not scored"))
        metrics.update(wall_s=time.monotonic()-begin, folder_bytes=disk_bytes(folder))
        append(out/"metrics.jsonl", metrics)
        state("accepted", "R1 frequency and cost only" if row else "control")
        q.say(f"{ident}  {summary['records']} records, {summary['steps']} steps, {metrics['wall_s']:.1f}s")
    except Exception as error:
        state("excluded", str(error))
        raise


def controls(out, info, started):
    for name in PILOT["extra_checks"]:
        verify_build(info)
        check_resources(out, started)
        job = dict(family_id="control", variant_id=name, prompt=None if name == "empty" else CONTROL,
                   limit=1 if name == "one_token" else 32)
        empty = [] if name == "empty" else read_empty(out)
        q.say(f"Control {name}")
        run_one(out, name, job, empty)


def read_empty(out):
    return study.parse_mct((out/"traces/empty/routing.mct").read_bytes()).records


def observe(out, started):
    until = time.monotonic() + 30
    while time.monotonic() < until:
        check_resources(out, started)
        time.sleep(2)
    check_resources(out, started)


def make_corpus():
    source = read_json(STUDY/"pilot.json")
    closed = read_json(STUDY/"closed.json")
    hashes = {h for family in closed["families"].values() for h in family["variants"].values()}
    corpus = {}
    for family in PILOT["families"]:
        spec = source[family]
        for variant in PILOT["variants"]:
            operation = spec["operation" if variant == "operation" else "base"]
            form = spec["alternate" if variant == "format" else "format"]
            prompt = "\n\n".join([spec["context"], operation, form])
            fingerprint = digest(prompt)
            require(fingerprint not in hashes, "Повтор задания")
            hashes.add(fingerprint)
            corpus[family+"/"+variant] = dict(family_id="E2-"+family, cluster_id="E2-"+family,
                variant_id=variant, category=family, split="pilot", language=spec["language"],
                operation=operation, format=form, prompt=prompt, prompt_sha256=fingerprint,
                rubric=spec["other" if variant == "operation" else "rubric"], limit=TARGET["max_tokens"])
    return corpus


def write_events(out, key, records, offset):
    # One line per selected expert. R1 supplies no token IDs, weights or ranks.
    folder = out/"events"
    folder.mkdir(exist_ok=True)
    weights = [h for k,h in TARGET["sha256"].items() if k.endswith(".gguf")]
    base = dict(build_id=TARGET["revision"], model_sha=digest("".join(weights)), run_id=out.name,
                request_id=key["request_id"], sequence_id=0, phase="decode",
                input_token_id=None, target_token_id=None, rank=None, weight_raw=None,
                weight_effective=None, reason="R1 MCT1, no graph journal")
    with gzip.open(folder/(key["load_id"]+".jsonl.gz"), "xt", encoding="utf8", compresslevel=1) as f:
        for i, (layer, ids) in enumerate(records):
            event = dict(**base, token_pos=i//40+1, layer=layer, owner=layer, record_index=i+offset)
            for expert in ids:
                event["expert_id"] = expert
                f.write(json.dumps(event, separators=(",", ":"))+"\n")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()] if path.exists() else []


def schedule(corpus):
    order = list(corpus) + PILOT["repeat_twice"] * 2
    return [(f"{i:02d}_"+key.replace("/", "_"), corpus[key]) for i,key in enumerate(order, 1)]


def main_block(out, info, started):
    study.verify_protocol(PLAN, read_json(STUDY/"closed.json"))
    study.verify_code0()
    verify_build(info)
    accepted = [r for r in rows(out/"attempts.jsonl") if r["state"] == "accepted"]
    require({r["variant_id"] for r in accepted if r["family_id"] == "control"} ==
            set(PILOT["extra_checks"]), "Не пройдены контрольные запуски")
    corpus = make_corpus()
    empty = read_empty(out)
    paths = [STUDY/name for name in ("protocol.md","manifest.json","closed.json","pilot.json")]
    paths += [Path(m.__file__) for m in (q, study)] + [Path(__file__)]
    hashes = {path.name:sha(path) for path in paths}
    if not (out/"manifest.json").exists():
        for path in paths:
            shutil.copyfile(path, out/("plan.json" if path.name == "manifest.json" else path.name))
        save(out/"manifest.json", dict(started=started, mode="R1", hashes=hashes,
                                      preflight_sha256=sha(out/"preflight.json"), plan=PLAN))
        for job in corpus.values():
            append(out/"corpus.jsonl", job)
    snapshot = read_json(out/"manifest.json")
    require(snapshot["hashes"] == hashes and snapshot["preflight_sha256"] == sha(out/"preflight.json"),
            "Сборка пилота изменилась, начните новый блок")
    observe(out, started)
    parents = {}
    previous = None
    for ident, job in schedule(corpus):
        key = (job["family_id"], job["variant_id"])
        successes = [r for r in accepted if r["load_id"].split("-retry")[0] == ident]
        if successes:
            parents.setdefault(key, successes[-1]["load_id"])
            continue
        attempts = [r for r in rows(out/"attempts.jsonl") if r["state"] == "planned"
                    and r["load_id"].split("-retry")[0] == ident]
        parent = attempts[-1]["load_id"] if attempts else parents.get(key)
        for retry in range(len(attempts), len(attempts)+2):
            name = ident + (f"-retry{retry}" if retry else "")
            verify_build(info)
            check_resources(out, started)
            q.say(f"R1 {name}")
            try:
                run_one(out, name, job, empty, parent)
            except (OSError, ValueError, TimeoutError) as error:
                q.say(str(error))
                if previous == str(error) or retry > len(attempts):
                    raise
                previous, parent = str(error), name
            else:
                parents.setdefault(key, name)
                previous = None
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="Continue after successful controls")
    args = parser.parse_args()
    if args.resume:
        out = args.resume.resolve()
        started = read_json(out/"control_build.json")["started"]
        info = read_json(out/"preflight.json")
    else:
        out = study.ROOT/"results"/datetime.now(timezone.utc).strftime("qwen4_specialization_%Y%m%dT%H%M%SZ")
        out.mkdir()
        q.say(str(out))
        info = q.preflight(q.MODEL, True)
        save(out/"preflight.json", info)
        verify_build(info)
        started = time.time()
        save(out/"control_build.json", dict(started=started, script=sha(Path(__file__)), bench=sha(Path(q.__file__))))
        (out/"traces").mkdir()
        observe(out, started)
        controls(out, info, started)
    main_block(out, info, started)


if __name__ == "__main__":
    main()
