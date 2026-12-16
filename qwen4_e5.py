"""E5 standalone fixed-token laboratory on open families only."""
import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from statistics import mean

import qwen4_pilot as p
import qwen4_map as mapping
from qwen4_expert_cache import append, require, save, sha
from qwen4_specialization import ROOT, STUDY, parse_mct, read_json

LAB = STUDY/"e5"
EPS = 1e-5
ENV = dict(p.TARGET["env"], GGML_CUDA_DISABLE_FUSION="1", GGML_CUDA_DISABLE_GRAPHS="1",
           LLAMA_MOE_CACHE_TRACE="routing.mct")
TARGETS = {tuple(r["pair"]):cat for r,cat in zip(p.PLAN["primary"],
           ("PY-FIX","PY-FIX","PY-FIX","PY-FIX","PY-GEN","LOG","LOG"))}
TARGETS.update({(33,168):"PY-FIX",(20,74):"MATH"})


def cases():
    jobs = []
    for line in (LAB/"open.tsv").read_text(encoding="utf8").splitlines():
        family,prompt,answer,pos = line.split("|")
        jobs.append(dict(family=family,prompt=prompt,answer=answer.replace("\\n","\n"),position=int(pos)))
    require(len(jobs)==len({r["family"] for r in jobs})==26,"Корпус E5")
    return jobs


def prepare(out, setup):
    out.mkdir()
    if setup:
        info = read_json(setup/"preflight.json")
    else:
        info = p.q.preflight(p.q.MODEL,True)
    p.verify_build(info)
    save(out/"preflight.json",info)
    build = out/"build"
    for cmd in (["cmake","-S",LAB,"-B",build,"-G","Visual Studio 17 2022","-A","x64",
                 f"-DLLAMA={p.q.ROOT.as_posix()}","-DCMAKE_VS_GLOBALS=VcpkgEnabled=false;VcpkgApplocalDeps=false"],
                ["cmake","--build",build,"--config","Release"]):
        subprocess.run(cmd,check=True,timeout=300,creationflags=p.q.HIDDEN)
    folder = out/"bin"
    folder.mkdir()
    for path in [build/"Release/e5.exe",p.q.BIN/"llama.dll",*p.q.BIN.glob("ggml*.dll")]:
        shutil.copyfile(path,folder/path.name)
    inputs = [*LAB.iterdir(),Path(__file__),STUDY/"manifest.json",STUDY/"protocol.md",
              ROOT/"report-data/e3/windows.jsonl.gz"]
    (out/"sources").mkdir()
    for path in inputs:
        shutil.copyfile(path,out/"sources"/path.name)
    save(out/"manifest.json",dict(revision=p.TARGET["revision"],env=ENV,ctx=4096,epsilon=EPS,
         sources={x.name:sha(x) for x in inputs},binaries={x.name:sha(x) for x in folder.iterdir()},
         started=time.time(),utc=p.utc()))
    p.observe(out,time.time())


def validate_layers(layers, records, job):
    require(len(layers)==40,"Число слоёв")
    for il,row in enumerate(layers):
        ids = row["ids"]
        require((il,tuple(ids))==records[il],"ID графа не совпали с MCT")
        for field in ("norm","raw","effective"):
            require(len(row[field])==8 and all(math.isfinite(x) and x>0 for x in row[field]),field)
        total = sum(row["raw"])
        require(max(abs(x/total-y) for x,y in zip(row["raw"],row["effective"]))<EPS,"Вес")
        intended = [e for e in ids if e in job.get("mask",[]) and il==job.get("layer")]
        require(row["applied"]==intended,"Неверная маска")


def verify(folder, jobs, mode):
    rows = p.rows(folder/"outputs.jsonl")
    trace = parse_mct((folder/"routing.mct").read_bytes())
    require(trace.version=="MCT1" and trace.expert_bytes==p.PLAN["code0"]["expert_bytes"]
            and trace.layers=={i:(0 if i<16 else 1 if i<24 else 2,i) for i in range(40)},
            "Геометрия MCT")
    require(len(rows)==len(jobs) and len(trace.records)==80*len(rows),"Неполная серия")
    for i,(r,j) in enumerate(zip(rows,jobs)):
        records = trace.records[i*80:(i+1)*80]
        n = len(r["prefix"])-1
        pos = j["position"]
        require(1<n<=32 and r["prefix"][-pos:]==r["answer"][:pos] and r["answer"][pos]==r["target"],
                "Граница эталона")
        require(all(il==k%40 and len(ids)==8*(n if k<39 else 1)
                    for k,(il,ids) in enumerate(records)),"Граница MCT")
        if mode=="lab":
            validate_layers(r["layers"],records[40:],j)
        else:
            require(r["layers"] is None,"Изменён обычный путь")
        r["route"] = records
    return rows


def execute(out, name, mode, jobs):
    meta = read_json(out/"manifest.json")
    p.verify_build(read_json(out/"preflight.json"))
    p.check_resources(out,meta["started"])
    folder = out/name
    folder.mkdir()
    p.q.say(f"{name}: {len(jobs)}")
    for j in jobs:
        append(folder/"jobs.jsonl",j)
    start = time.monotonic()
    command = [out/"bin/e5.exe",p.q.MODEL,mode]
    with (folder/"jobs.jsonl").open("rb") as inp, (folder/"outputs.jsonl").open("wb") as stdout, (
            folder/"engine.log").open("wb") as stderr:
        result = subprocess.run(command,stdin=inp,stdout=stdout,stderr=stderr,cwd=folder,
                                env=dict(p.q.environment(),**ENV),timeout=1800,creationflags=p.q.HIDDEN)
    save(folder/"process.json",dict(exit=result.returncode,elapsed_s=time.monotonic()-start,
                                    command=command,utc=p.utc()))
    require(result.returncode==0,"Ошибка процесса "+name)
    rows = verify(folder,jobs,mode)
    save(folder/"verified.json",dict(count=len(rows),hashes={x.name:sha(x) for x in folder.iterdir()}))
    return rows


def equivalent(a,b):
    require(all(a[k]==b[k] for k in ("prefix","target","answer","rank","best","route")),
            "Изменился вход, ранг или маршрут")
    require(all(abs(a[k]-b[k])<=EPS for k in ("logit","margin","nll")),"Превышен численный фон")


def baseline(out):
    jobs = [j for j in cases() for _ in range(2)]
    stock = execute(out,"stock","stock",jobs)
    observed = execute(out,"observe","lab",jobs)
    for i,(a,b) in enumerate(zip(stock,observed)):
        equivalent(stock[i-i%2],a)
        equivalent(a,b)
    save(out/"gate.json",dict(repetitions=2,prefixes=len(jobs)//2,
         max_delta={k:max(abs(a[k]-b[k]) for a,b in zip(stock,observed)) for k in ("logit","margin","nll")},
         route_changes=0,rank_changes=0))
    p.q.say("Baseline OK")
    return observed[::2]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup",type=Path)
    args = parser.parse_args()
    out = ROOT/"results"/p.datetime.now(p.timezone.utc).strftime("qwen4_e5_%Y%m%dT%H%M%SZ")
    p.q.say(str(out))
    prepare(out,args.setup)
    baseline(out)
