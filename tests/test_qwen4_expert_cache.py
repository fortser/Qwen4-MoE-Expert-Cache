"""Offline checks, no GPU, model or Studio required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import qwen4_expert_cache as q


def sample(name, block, rate):
    row = dict(task="project",index=0,prompt_sha="p",limit=300,input=330,output=300,
               finish="length",cached=0,early=False,quality=True,decode=rate,total=300/rate+1,
               response_sha="r",uploaded_mib=0)
    actual = dict(ctx=120064,kv="q8_0",flash=True,batch=2048,slots=1,template="same",ub=1024,
                  weights=[2324],layers=42,mode="mmap",direct_io=False,groups=[1],device_lookup=[1],
                  cache_mib=0 if name=="fixed0" else 5114,gpu_mib=2324)
    return dict(name=name,block=block,folder=f"{block}_{name}",trace=False,rows=[row],engine="x",
                actual=actual,warm_s=0,load_s=20)


class TestExperiment(unittest.TestCase):
    def test_trace_and_device_can_have_different_capacity(self):
        schema = [(0,0,0,1027,256),(1,16,16,513,256)]
        source = [("16","q5_K","1027"),("8","q6_K","513")]
        target = [("16","q5_K","1026"),("8","q6_K","512")]
        result = q.target_geometry(schema,source,target)
        self.assertEqual([g[3] for g in result],[1026,512])
        with self.assertRaises(ValueError):
            q.target_geometry(schema,source,target[::-1])

    def test_threshold_and_mad(self):
        trials = []
        for i,speed in enumerate([41,48,42,40,30],1):
            trials.extend([sample("fixed0",i,20),sample("cache",i,speed)])
        data,excluded = q.paired(trials)
        self.assertFalse(excluded)
        self.assertEqual(data[0]["at_least_2"],4)
        self.assertEqual(data[0]["median"],2.05)
        self.assertIn("подтверждено",data[0]["status"])
        self.assertIsNotNone(data[0]["ci95"])
        with tempfile.TemporaryDirectory() as tmp:
            q.report(Path(tmp),trials,[],{},"unit test")
            self.assertEqual(json.loads((Path(tmp)/"comparisons.json").read_text(encoding="utf8"))["results"],data)

    def test_no_pooling(self):
        trials = []
        for i in range(1,6):
            trials.extend([sample("fixed0",i,20),sample("cache",i,40)])
        trials[1]["trace"] = True
        trials[3]["rows"][0]["cached"] = 1
        trials[5]["actual"]["ctx"] = 8192
        trials[7]["actual"]["groups"] = [2]
        data,excluded = q.paired(trials)
        self.assertEqual(len(excluded),2)
        self.assertEqual([s["n"] for s in data],[1,1])

    def test_no_credit_for_quality_or_build_change(self):
        a,b = sample("empty",1,20),sample("hot",1,50)
        for key,value in (("quality",False),("output",299),("early",True),("prompt_sha","q")):
            c = sample("hot",1,50)
            c["rows"][0][key] = value
            self.assertFalse(q.paired([a,c])[0])
        b["engine"]="y"
        self.assertFalse(q.paired([a,b])[0])

    def test_cohort_selection_and_readback(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            schema = [(0,0,0,8,256),(0,1,1,8,256)]
            counts = q.Counter({(i,e):100-e for i in (0,1) for e in range(9)})
            profiles = q.select_profile(out,schema,{"code0":counts,"agent0":counts},{"code6":counts})
            self.assertEqual(len(profiles["hot"][2]),8)
            self.assertEqual(len(profiles["neutral"][2]),8)
            folder = out/"test"
            folder.mkdir()
            prof = profiles["tiny1"]
            (folder/"ids.csv").write_bytes(prof[0].read_bytes())
            (folder/"engine.log").write_text("seed check: 6 expert copies verified, 0 mismatches, 0 evicted")
            rows = "G,0,0,0,8,256\nG,0,1,1,8,256\nR,0,0,4,0\nR,0,0,6,1\nT,80,20\n"
            (folder/"resident.csv").write_text(rows)
            self.assertFalse(q.audit(folder,prof,schema,True)["missing"])
            (folder/"resident.csv").write_text(rows.replace("6,1","5,1"))
            with self.assertRaises(ValueError):
                q.audit(folder,prof,schema,True)

    def test_generated_commands(self):
        cfg = q.Config(5120)
        cmd = cfg.argv(q.MODEL,9999)
        self.assertEqual([x if x!="5120" else "0" for x in cmd],q.Config(0).argv(q.MODEL,9999))
        self.assertIn("-cmoe",cmd)
        self.assertNotIn("-cmoe",q.Config("auto",False).argv(q.MODEL,9999))
        with patch.dict(q.os.environ,{"LLAMA_MOE_CACHE_TRACE":"old","LLAMA_ARG_MODEL":"other"}):
            self.assertNotIn("LLAMA_MOE_CACHE_TRACE",q.environment())
            self.assertNotIn("LLAMA_ARG_MODEL",q.environment())
