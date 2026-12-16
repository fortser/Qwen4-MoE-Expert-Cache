"""Post-hoc numerical control series, kept separate from the frozen main selection."""
import argparse
from pathlib import Path

import qwen4_intervene as pick
import qwen4_e5 as lab
from qwen4_expert_cache import require, save, sha
from qwen4_specialization import read_json


def jobs_for(run,base):
    tasks = lab.cases()
    target = read_json(run/"plan.json")["targets"][-1]
    require((target["layer"],target["a"])==(20,74),"Неверная пара")
    training = [r for r in pick.m.read_counts(lab.ROOT/"report-data/e3")
                if r["variant_id"]=="base" and r["steps"]>=8]
    rates = pick.m.family_rates(training,0)[20*256:21*256]
    jobs = []
    for i,task in enumerate(tasks):
        if not task["family"].startswith("MATH"):
            continue
        row = base[i]["layers"][20]
        controls = {b:pick.distance(row,74,b,rates) for b in target["controls"] if b in row["ids"]}
        b = min(controls,key=lambda k:(controls[k]["distance"],k))
        block = dict(layer=20,a=74,b=b,absent=next(x for x in range(256) if x not in row["ids"]))
        for j in pick.variants(block,task):
            jobs.append(dict(j,index=i,control=b,**controls[b]))
    # Verify the ten digit IDs with this GGUF and the same tokenization call.
    jobs.append(dict(tasks[-1],answer="0123456789",position=1,label="digits"))
    return jobs


def analyze(run,dest):
    base = pick.checked_baseline(run)
    for name,checksum in read_json(run/"numbers/verified.json")["hashes"].items():
        require(sha(run/"numbers"/name)==checksum,"Изменены измерения")
    jobs = jobs_for(run,base)
    require(lab.p.rows(run/"numbers/jobs.jsonl")==jobs,"Изменены числовые условия")
    rows = lab.verify(run/"numbers",jobs,"lab")
    digits = rows[-1]["answer"]
    require(len(digits)==len(set(digits))==10,"Токенизация цифр")
    output = []
    for j,row in zip(jobs[:-1],rows[:-1]):
        ref = base[j["index"]]
        require(row["route"][:61]==ref["route"][:61] and row["target"]==ref["target"] and
                row["prefix"]==ref["prefix"],"Префикс до вмешательства")
        if j["label"] in ("C0","C1","C2","C6"):
            lab.equivalent(ref,row)
        output.append(dict(family=j["family"],label=j["label"],control=j["control"],
                           matched=j["matched"],norm_ratio=j["norm_ratio"],weight_ratio=j["weight_ratio"],
                           target_digit=digits.index(row["target"]),best_id=row["best"],
                           best_digit=digits.index(row["best"]) if row["best"] in digits else None,
                           nll=row["nll"],delta=row["nll"]-ref["nll"],rank=row["rank"],margin=row["margin"]))
    save(dest/"numbers.json",dict(post_hoc=True,digits=digits,conditions=output,
                                 hashes=read_json(run/"numbers/verified.json")["hashes"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--audit-only",action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    if not args.audit_only:
        jobs = jobs_for(run,pick.checked_baseline(run))
        save(run/"numbers_plan.json",dict(utc=lab.p.utc(),script=sha(Path(__file__)),jobs=jobs))
        lab.execute(run,"numbers","lab",jobs)
    analyze(run,args.out)
