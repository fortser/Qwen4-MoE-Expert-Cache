"""Choose controls from unperturbed E5 prefixes, freeze, then run C0–C6."""
import argparse
import math
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean

import qwen4_e5 as lab
import qwen4_map as m
from qwen4_expert_cache import require, save, sha
from qwen4_specialization import ROOT, read_json


def distance(row, a, b, frequencies):
    i,j = row["ids"].index(a),row["ids"].index(b)
    ratios = [row[k][i]/row[k][j] for k in ("norm","effective")]
    return dict(distance=sum(abs(math.log(x)) for x in ratios)+abs(frequencies[a]-frequencies[b]),
                norm_ratio=ratios[0],weight_ratio=ratios[1],matched=all(.5<=x<=2 for x in ratios))


def choose(baselines, cases=None, targets=None, unique=False):
    training = [r for r in m.read_counts(ROOT/"report-data/e3") if r["variant_id"]=="base"]
    rates = [m.family_rates([r for r in training if r["steps"]>=end],i)
             for i,end in enumerate((8,32))]
    cases = cases or lab.cases()
    results = []
    for (layer,a),cat in (targets or lab.TARGETS).items():
        candidates = defaultdict(list)
        active = {}
        subsets = ["own" if j["family"][:-3]==cat else "other" for j in cases]
        for i,(record,job) in enumerate(zip(baselines,cases)):
            row = record["layers"][layer]
            if a not in row["ids"]:
                continue
            freq = rates[int(job["position"]>8)][256*layer:256*(layer+1)]
            active[i] = {}
            for b in row["ids"]:
                if b!=a:
                    score = distance(row,a,b,freq)
                    active[i][b] = score
                    candidates[b].append(score["distance"])
        controls = sorted(candidates,key=lambda b:(mean(candidates[b]),b))[:5]
        blocks = []
        for group in ("own","other"):
            for i,options in active.items():
                if subsets[i]!=group or sum(b["group"]==group for b in blocks)>=3:
                    continue
                if unique and any(b["family"]==cases[i]["family"] for b in blocks):
                    continue
                possible = [b for b in controls if b in options]
                if not possible:
                    continue
                b = min(possible,key=lambda key:(options[key]["distance"],key))
                ids = baselines[i]["layers"][layer]["ids"]
                absent = next(x for x in range(256) if x not in ids)
                blocks.append(dict(index=i,family=cases[i]["family"],group=group,layer=layer,
                                   a=a,b=b,absent=absent,**options[b]))
        results.append(dict(layer=layer,a=a,category=cat,controls=controls,blocks=blocks,
                            active=[cases[i]["family"] for i in active],
                            eligible={group:subsets.count(group) for group in ("own","other")}))
    return results


def variants(block,job):
    a,b = block["a"],block["b"]
    for label,mask,factor in (("C0",[],1),("C1",[a],1),("C2",[block["absent"]],0),
                              ("C3half",[a],.5),("C3",[a],0),("C4half",[b],.5),
                              ("C4",[b],0),("C5",[a,b],0),("C6",[],1)):
        yield dict(job,label=label,mask=mask,factor=factor,layer=block["layer"] if mask else -1)


def checked_baseline(out):
    manifest = read_json(out/"manifest.json")
    for name,checksum in manifest["binaries"].items():
        require(sha(out/"bin"/name)==checksum,"Изменился бинарный файл")
    for path in [Path(lab.__file__),*lab.LAB.iterdir(),ROOT/"report-data/e3/windows.jsonl.gz"]:
        require(sha(path)==manifest["sources"][path.name],"Изменён источник "+path.name)
    jobs = [j for j in lab.cases() for _ in range(2)]
    ref = lab.verify(out/"stock",jobs,"stock")
    observed = lab.verify(out/"observe",jobs,"lab")
    for i,row in enumerate(observed):
        lab.equivalent(ref[i-i%2],ref[i])
        lab.equivalent(ref[i],row)
    require(read_json(out/"gate.json")["prefixes"]==len(jobs)//2,"Нет допуска")
    return observed[::2]


def run(out):
    base = checked_baseline(out)
    plan = choose(base)
    jobs = [v for item in plan for block in item["blocks"]
            for v in variants(block,lab.cases()[block["index"]])]
    require(jobs and not (out/"plan.json").exists(),"Пустой или уже зафиксированный план")
    shutil.copyfile(__file__,out/"sources"/Path(__file__).name)
    save(out/"plan.json",dict(targets=plan,utc=lab.p.utc(),script=sha(Path(__file__)),
                              observation=sha(out/"observe/outputs.jsonl")))
    print([(p["layer"],p["a"],len(p["active"]),len(p["blocks"])) for p in plan],flush=True)
    lab.execute(out,"interventions","lab",jobs)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    run(parser.parse_args().run.resolve())
