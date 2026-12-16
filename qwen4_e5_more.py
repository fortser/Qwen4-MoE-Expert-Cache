"""Separate open diagnostic for (23,128) and marginal effects at all active positions."""
import argparse
import shutil
from pathlib import Path

import qwen4_intervene as pick
from qwen4_e5 import cases, equivalent, execute, verify, p
from qwen4_expert_cache import require, save, sha
from qwen4_specialization import read_json


def headings():
    # Same six LOG families, never add these positions to the 26 original clusters.
    template = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think></think>")
    topics = ("Locale","Version","Queue","Checksum","Tests","Encoding")
    result = []
    for topic,j in zip(topics,[j for j in cases() if j["family"].startswith("LOG")]):
        for pos in (1,2,3):
            result.append(dict(j,prompt=template.format(topic+" heading"),position=pos,
                               answer=j["answer"]+" diagnosis"))
    return result


def remaining(plan,base):
    result = []
    for target in plan:
        existing = {b["family"] for b in target["blocks"]}
        for i,j in enumerate(cases()):
            if j["family"] in existing or j["family"] not in target["active"]:
                continue
            layer,a = target["layer"],target["a"]
            require(a in base[i]["layers"][layer]["ids"],"Нет ID в маршруте")
            for label in ("C0","C3","C6"):
                mask = label=="C3"
                result.append(dict(j,label=label,index=i,layer=layer if mask else -1,
                                   mask=[a] if mask else [],factor=0 if mask else 1))
    return result


def check_recovery(baseline,jobs,rows):
    for j,r in zip(jobs,rows):
        if j["label"] in ("C0","C1","C2","C6"):
            equivalent(baseline[j["index"]],r)


def run(out):
    base = pick.checked_baseline(out)
    plan = read_json(out/"plan.json")["targets"]
    main = [dict(j,index=b["index"]) for t in plan for b in t["blocks"]
            for j in pick.variants(b,cases()[b["index"]])]
    check_recovery(base,main,verify(out/"interventions",main,"lab"))
    shutil.copyfile(__file__,out/"sources"/Path(__file__).name)
    more = remaining(plan,base)
    save(out/"extension.json",dict(utc=p.utc(),script_sha256=sha(Path(__file__)),
         headings=headings(),extra=len(more),selection="first active position per family, max three"))
    jobs = [j for j in headings() for _ in range(2)]
    stock = execute(out,"heading_stock","stock",jobs)
    observed = execute(out,"heading_observe","lab",jobs)
    for i,(ref,test) in enumerate(zip(stock,observed)):
        equivalent(stock[i-i%2],ref)
        equivalent(ref,test)
    subset = pick.choose(observed[::2],headings(),{(23,128):"LOG"},unique=True)
    save(out/"heading_plan.json",dict(utc=p.utc(),targets=subset))
    extra = [dict(j,index=b["index"]) for b in subset[0]["blocks"]
             for j in pick.variants(b,headings()[b["index"]])]
    if extra:
        check_recovery(observed[::2],extra,execute(out,"heading_mask","lab",extra))
    check_recovery(base,more,execute(out,"remaining","lab",more))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    run(parser.parse_args().run.resolve())
