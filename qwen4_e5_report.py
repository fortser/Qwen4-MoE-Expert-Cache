"""Audit E5 graph events and reproduce summaries from compact measurements."""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import qwen4_e5 as lab
import qwen4_intervene as pick
import qwen4_e5_more as more
from qwen4_expert_cache import require, save, sha
from qwen4_specialization import read_json
from qwen4_validation import bootstrap


def audit_run(run, dest):
    ordinary = pick.checked_baseline(run)
    jobs = [j for j in more.headings() for _ in range(2)]
    stock = lab.verify(run/"heading_stock",jobs,"stock")
    observed = lab.verify(run/"heading_observe",jobs,"lab")
    for i,row in enumerate(observed):
        lab.equivalent(stock[i-i%2],stock[i])
        lab.equivalent(stock[i],row)
    main = read_json(run/"plan.json")
    extra = read_json(run/"heading_plan.json")
    require(main["observation"]==sha(run/"observe/outputs.jsonl") and
            main["script"]==sha(run/"sources/qwen4_intervene.py"),"Изменён отбор")
    require(main["targets"]==pick.choose(ordinary) and extra["targets"]==pick.choose(
            observed[::2],more.headings(),{(23,128):"LOG"},unique=True),"Изменились контроли")
    manifest = read_json(run/"manifest.json")
    for name,checksum in manifest["sources"].items():
        require(sha(run/"sources"/name)==checksum,"Изменён снимок")
    files = {}
    for path in sorted(run.glob("*/verified.json")):
        if path.parent.name=="numbers":
            continue  # post-hoc verification in qwen4_e5_numbers, separate denominator
        item = read_json(path)
        for name,checksum in item["hashes"].items():
            require(sha(path.parent/name)==checksum,"Изменён артефакт "+name)
        require(read_json(path.parent/"process.json")["exit"]==0,"Ошибка процесса")
        files[path.parent.name] = item
    portable = []
    for name,plan,base,source in (("interventions",main,ordinary,lab.cases()),
                                  ("heading_mask",extra,observed[::2],more.headings()),
                                  ("remaining",main,ordinary,lab.cases())):
        if name=="remaining":
            jobs = more.remaining(plan["targets"],base)
            blocks = [dict(index=j["index"],family=j["family"],layer=j["layer"],a=j["mask"][0])
                      for j in jobs if j["label"]=="C3"]
        else:
            blocks = [b for t in plan["targets"] for b in t["blocks"]]
            jobs = [dict(j,index=b["index"]) for b in blocks for j in pick.variants(b,source[b["index"]])]
        if not blocks:
            continue
        actual = lab.p.rows(run/name/"jobs.jsonl")
        require([j if "index" in j else dict(j,index=x["index"]) for j,x in zip(actual,jobs)]==jobs
                and len(actual)==len(jobs),
                "Нарушен порядок вмешательств")
        rows = lab.verify(run/name,jobs,"lab")
        more.check_recovery(base,jobs,rows)
        width = 3 if name=="remaining" else 9
        for i,(job,row) in enumerate(zip(jobs,rows)):
            block = blocks[i//width]
            il = block["layer"]
            ref = base[block["index"]]
            require(all(row[k]==ref[k] for k in ("prefix","answer","target")) and
                    row["route"][:41+il]==ref["route"][:41+il],"Изменения до маски")
            for k in ("ids","raw","effective","norm"):
                require(ref["layers"][il][k]==row["layers"][il][k],"Изменился вход маски")
            compact = {k:row[k] for k in ("target","best","rank","margin","logit","nll")}
            compact.update(series=name,block=i//width,case=block,label=job["label"],
                           position=job["position"],input_token=row["prefix"][-1],offset=len(row["prefix"])-1,
                           multiplier=job["factor"],mask=job["mask"],graph=row["layers"][il],
                           changed_layers=[l for l in range(40) if row["route"][40+l]!=ref["route"][40+l]],
                           route_sha256=lab.p.digest(json.dumps(row["route"])))
            portable.append(compact)
    with gzip.open(dest/"measurements.jsonl.gz","wt",encoding="utf8") as f:
        for row in portable:
            print(json.dumps(row,separators=(",",":")),file=f)
    save(dest/"evidence.json",dict(run=run.name,manifest=manifest,files=files,
         primary=main,heading=extra,extension=read_json(run/"extension.json"),gate=read_json(run/"gate.json"),
         heading_gate=dict(prefixes=len(stock)//2,repetitions=2,route_changes=0,
                           max_delta={k:max(abs(a[k]-b[k]) for a,b in zip(stock,observed))
                                      for k in ("logit","margin","nll")}),
         measurements_sha256=sha(dest/"measurements.jsonl.gz")))


def contrast(block):
    labels = {"C0","C3","C6"}
    if "C5" in block:
        labels.update(("C1","C2","C3half","C4half","C4","C5"))
    require(set(block)==labels,"Неполный блок")
    base = block["C0"]
    for label in ("C1","C2","C6") if "C5" in block else ("C6",):
        other = block[label]
        require(all(base[k]==other[k] for k in ("route_sha256","rank","target","best")) and
                all(abs(base[k]-other[k])<=lab.EPS for k in ("nll","logit","margin")),"Контроль C0–C6")
    d = {label:r["nll"]-base["nll"] for label,r in block.items()}
    result = dict(delta=d["C3"],rank_change=block["C3"]["rank"]-base["rank"],
                  margin_change=block["C3"]["margin"]-base["margin"])
    if "C5" in block:
        result.update(half=d["C3half"],control_half=d["C4half"],control=d["C4"],
                      difference=d["C3"]-d["C4"],both=d["C5"],interaction=d["C5"]-d["C3"]-d["C4"])
    return result


def analyze(src,dest):
    evidence = read_json(src/"evidence.json")
    path = src/"measurements.jsonl.gz"
    require(sha(path)==evidence["measurements_sha256"],"Изменены измерения")
    blocks = defaultdict(dict)
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            block = blocks[r["series"],r["block"]]
            expected = {"C0":[],"C1":["a"],"C2":["absent"],"C3":["a"],"C3half":["a"],
                        "C4":["b"],"C4half":["b"],"C5":["a","b"],"C6":[]}[r["label"]]
            require(r["mask"]==[r["case"][key] for key in expected] and
                    sorted(r["graph"]["applied"])==sorted(r["mask"] if r["label"]!="C2" else []),
                    "Некорректная маска")
            require(r["label"] not in block,"Повтор условия")
            block[r["label"]] = r
    values = defaultdict(list)
    with pick.m.csv_out(dest/"effects.csv",
            "series family layer a b position matched group delta rank_change margin_change half control_half control difference both interaction") as w:
        for (series,i),block in blocks.items():
            result = contrast(block)
            b = block["C0"]["case"]
            w.writerow([series,b["family"],b["layer"],b["a"],b.get("b",""),block["C0"]["position"],
                        b.get("matched",""),b.get("group",""),*result.values()]+[""]*(9-len(result)))
            values[series=="heading_mask",b["layer"],b["a"]].append(dict(**b,**result))
    summary = {}
    for section in ("primary","heading"):
        for t in evidence[section]["targets"]:
            layer,a = t["layer"],t["a"]
            records = values[section=="heading",layer,a]
            if section=="primary":
                require(sorted(t["active"])==sorted(r["family"] for r in records),"Потеря активных позиций")
            by_group = {}
            for g,n in t["eligible"].items():
                if not n:
                    continue
                data = [r for r in records if (r["family"][:-3]==t["category"])==(g=="own")]
                active = [r["delta"] for r in data]
                matched = [r for r in data if r.get("matched")]
                item = dict(eligible=n,measured=len(data),matched=len(matched),
                            conditional=mean(active) if active else None,
                            marginal=sum(active)/n if section=="primary" else None,
                            worse=sum(x>lab.EPS for x in active),better=sum(x < -lab.EPS for x in active))
                for field in ("difference","interaction"):
                    v = [r[field] for r in matched]
                    if v:
                        item[field] = dict(mean=mean(v),ci95=bootstrap([v]) if len(v)>1 else None)
                by_group[g] = item
            summary[f"{section}-{layer}-{a}"] = dict(category=t["category"],active=len(t["active"]),
                                                      groups=by_group)
    save(dest/"summary.json",dict(passes=sum(r["count"] for r in evidence["files"].values()),
         blocks=len(blocks),full_blocks=sum("C5" in b for b in blocks.values()),
         sensitive=sum(abs(contrast(b)["delta"])>lab.EPS for b in blocks.values()),
         max_recovery_error=max(abs(b["C6"]["nll"]-b["C0"]["nll"]) for b in blocks.values()),targets=summary))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run",type=Path)
    inputs.add_argument("--counts",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.run:
        audit_run(args.run,args.out)
    analyze(args.counts or args.out,args.out)
