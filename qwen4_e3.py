"""E3 open R1 map collection, one server per request."""
import argparse
import shutil
import time
from pathlib import Path

import qwen4_corpus as corpus
import qwen4_pilot as p
import qwen4_pilot_report as audit
from qwen4_expert_cache import require, sha, save, append
from qwen4_specialization import STUDY, ROOT, read_json


def measure_lengths(out, jobs):
    with p.q.server(out/"tokenizer", p.q.BIN/"llama-server.exe", p.q.MODEL,
                    p.q.Config(5120), trace=True) as (port, meta):
        p.verify_server(out/"tokenizer", meta)
        for job in jobs:
            request = dict(messages=[dict(role="user", content=job["prompt"])],
                           chat_template_kwargs=dict(enable_thinking=False))
            text = p.q.request(port, "/apply-template", request)["prompt"]
            ids = p.q.request(port, "/tokenize", dict(content=text, add_special=True, parse_special=True))["tokens"]
            append(out/"lengths.jsonl", dict(id=job["family_id"], v=job["variant_id"], size=len(ids),
                                            sha=p.digest(text), kind=job["length_group"]))


def prepare(out, jobs):
    out.mkdir()
    p.q.say(str(out))
    info = p.q.preflight(p.q.MODEL, True)
    save(out/"preflight.json", info)
    p.verify_build(info)
    (out/"traces").mkdir()
    started = time.time()
    save(out/"start.json", dict(started=started))
    p.observe(out, started)
    p.controls(out, info, started)
    for n in (100,149):
        p.check_resources(out, started)
        folder = out/"traces"/f"probe_{n}"
        with p.q.server(folder, p.q.BIN/"llama-server.exe", p.q.MODEL, p.q.Config(5120),
                        trace=True) as (port, meta):
            p.verify_server(folder,meta)
            prompt = "\n".join(f"Record {k}: marked blue, bin {k%6}." for k in range(n))
            p.collect(port, folder, prompt+"\nWhich bin contains record 41? Explain briefly.",16)
    measure_lengths(out, jobs)


def verify_controls(out):
    accepted = {r["variant_id"] for r in p.rows(out/"attempts.jsonl")
                if r["family_id"] == "control" and r["state"] == "accepted"}
    require(accepted == set(p.PILOT["extra_checks"]), "Нет трёх контролей")
    empty = p.read_empty(out)
    for name in ("one_token","early_eos","probe_100","probe_149"):
        folder = out/"traces"/name
        row = read_json(folder/"request.json")
        meta = read_json(folder/"load.json")
        require(meta["exit"] == 0, "Нештатное завершение")
        p.verify_server(folder,meta)
        trace = p.study.parse_mct((folder/"routing.mct").read_bytes())
        widths = p.prompt_blocks((folder/"engine.log").read_text(encoding="utf8"), row["input"])
        p.decode(trace, empty, row, widths)
        audit.verify_lookups(trace.records, empty, row)
        require(row["delta"]["n_decode_total"] == len(widths)+row["output"]-1, "Счётчик декода")
        if name.startswith("probe"):
            require(1024 < row["input"] <= 2048 and sum(w > 32 for w in widths) == 2,
                    "Неверный длинный контроль")
    return empty


def validate_lengths(jobs, lengths):
    require(len(lengths) == len(jobs), "Нет токенизации корпуса")
    for j,r in zip(jobs, lengths):
        require((r["id"],r["v"],r["kind"]) == (j["family_id"],j["variant_id"],j["length_group"]),
                "Порядок токенизации")
        lo, hi = (128,512) if r["kind"] == "short" else (1024,2048)
        require(lo <= r["size"] <= hi, "Длина вне диапазона "+r["id"])
        j.update(rendered_sha256=r["sha"], input_tokens=r["size"])


def freeze(out, jobs, screening, extra_paths=()):
    paths = [STUDY/name for name in ("protocol.md","manifest.json","closed.json","pilot.json","open.txt")]
    paths += [Path(mod.__file__) for mod in (p.q,p.study,p,audit,corpus)] + [Path(__file__)]
    paths.extend(extra_paths)
    hashes = {path.name:sha(path) for path in paths}
    hashes["preflight"] = sha(out/"preflight.json")
    if not (out/"manifest.json").exists():
        snapshots = out/"sources"
        snapshots.mkdir()
        for path in paths:
            shutil.copyfile(path, snapshots/path.name)
        for job in jobs:
            append(out/"corpus.jsonl",job)
        save(out/"manifest.json",dict(hashes=hashes, screening=screening, mode="R1", plan=p.PLAN,
                                      start=p.utc(), corpus_sha256=sha(out/"corpus.jsonl")))
    saved = read_json(out/"manifest.json")
    require(hashes == saved["hashes"] and saved["corpus_sha256"] == sha(out/"corpus.jsonl")
            and jobs == p.rows(out/"corpus.jsonl"), "Смена конфигурации, нужен новый блок")


def ident(i, job):
    return f"{i:03}_{job['category']}_{job['variant_id']}"


def run(out, jobs, validation=False):
    info = read_json(out/"preflight.json")
    p.verify_build(info)
    p.study.verify_code0()
    screening = corpus.screen(jobs, validation)
    empty = verify_controls(out)
    validate_lengths(jobs, p.rows(out/"lengths.jsonl"))
    extra = [STUDY/"validation.txt", STUDY/"e4.md", ROOT/"qwen4_e4.py",
             ROOT/"report-data/e3/evidence.json"] if validation else []
    freeze(out, jobs, screening, extra)
    started = read_json(out/"start.json")["started"] if validation else p.time.time()
    p.observe(out, started)
    completed = {r["load_id"].split("-retry")[0]:r for r in p.rows(out/"validated.jsonl")}
    for i,job in enumerate(jobs,1):
        base = ident(i,job)
        if base in completed:
            row = completed[base]
            require(row["prompt_sha256"] == job["prompt_sha256"], "Другая задача")
            audit.check_attempt(out,row,empty,False)
            continue
        previous = [r["load_id"] for r in p.rows(out/"attempts.jsonl")
                    if r["state"] == "planned" and r["load_id"].split("-retry")[0] == base]
        for attempt in range(2):
            p.verify_build(info)
            p.check_resources(out,started)
            name = base if not previous else f"{base}-retry{len(previous)}"
            p.q.say(f"{'E4' if validation else 'E3'} {name} / {len(jobs)}")
            try:
                p.run_one(out,name,job,empty,previous[-1] if previous else None)
                row = p.rows(out/"metrics.jsonl")[-1]
                require((row["load_id"],row["input"],row["rendered_sha256"]) ==
                        (name,job["input_tokens"],job["rendered_sha256"]), "Изменился запрос")
                audit.check_attempt(out,row,empty,False)
                append(out/"validated.jsonl",row)
                break
            except (ValueError, OSError) as exc:
                append(out/"errors.jsonl",dict(load_id=name,utc=p.utc(),reason=str(exc)))
                p.q.say(str(exc))
                if attempt:
                    raise
                previous.append(name)
    require(len(p.rows(out/"validated.jsonl")) == len(jobs), "Неполный сбор")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    jobs = corpus.corpus()
    if args.resume:
        out = args.resume.resolve()
    else:
        out = ROOT/"results"/p.datetime.now(p.timezone.utc).strftime("qwen4_e3_%Y%m%dT%H%M%SZ")
        prepare(out,jobs)
    run(out,jobs)
