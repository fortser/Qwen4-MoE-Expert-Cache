import copy
import json
import tempfile
import unittest
from pathlib import Path

import qwen4_e5 as lab
import qwen4_e5_more as more
import qwen4_e5_report as report
import qwen4_intervene as intervention
from qwen4_specialization import ROOT, read_json


class ProbeChecks(unittest.TestCase):
    def test_source_clusters(self):
        jobs = lab.cases()
        self.assertEqual(len(jobs),26)
        self.assertEqual(len(lab.TARGETS),9)
        self.assertEqual({j["family"] for j in more.headings()},
                         {j["family"] for j in jobs if j["family"].startswith("LOG-")})
        self.assertTrue(all(1<=j["position"]<=9 for j in jobs))

    def test_match_uses_norm_and_weight(self):
        row = dict(ids=[10,20],norm=[1,2],effective=[.4,.2])
        match = intervention.distance(row,10,20,[.1]*256)
        self.assertTrue(match["matched"])
        row["norm"][1] = 2.1
        self.assertFalse(intervention.distance(row,10,20,[.1]*256)["matched"])

    def test_noop_changes_are_rejected(self):
        base = dict(prefix=[1,2],answer=[2,3],target=3,rank=1,best=3,route=[(3,4)],
                    logit=10.,margin=5.,nll=.1)
        lab.equivalent(base,dict(base,nll=.1+lab.EPS/2))
        for update in (dict(route=[(4,3)]),dict(logit=11),dict(rank=2),dict(nll=float("nan"))):
            with self.assertRaises(ValueError):
                lab.equivalent(base,dict(base,**update))

    def test_mask_scope_and_rank(self):
        records = [(i,tuple(range(8))) for i in range(40)]
        layers = [dict(ids=list(ids),applied=[],effective=[.125]*8,raw=[.01]*8,norm=[1.]*8)
                  for i,ids in records]
        layers[5]["applied"] = [1]
        job = dict(layer=5,mask=[1,128])
        lab.validate_layers(layers,records,job)
        for key,value in (("ids",list(reversed(range(8)))),("effective",[.12]*8),
                          ("norm",[0]*8),("applied",[1])):
            bad = copy.deepcopy(layers)
            bad[6][key] = value
            with self.assertRaises(ValueError):
                lab.validate_layers(bad,records,job)

    def test_control_order_and_interaction(self):
        variants = list(intervention.variants(dict(a=4,b=7,absent=9,layer=3),{}))
        self.assertEqual([x["mask"] for x in variants],[[],[4],[9],[4],[4],[7],[7],[4,7],[]])
        block = {x["label"]:dict(route_sha256="x",target=1,best=1,rank=1,nll=1.,logit=2.,margin=1.)
                 for x in variants}
        for key,value in (("C3",2.),("C4",3.),("C5",4.5)):
            block[key]["nll"] = value
        self.assertEqual(report.contrast(block)["interaction"],.5)
        block["C6"]["nll"] = 3.
        with self.assertRaises(ValueError):
            report.contrast(block)
        del block["C6"]
        with self.assertRaises(ValueError):
            report.contrast(block)

    def test_portable_results(self):
        folder = ROOT/"report-data/e5"
        with tempfile.TemporaryDirectory() as name:
            dest = Path(name)
            report.analyze(folder,dest)
            self.assertEqual(read_json(folder/"summary.json"),read_json(dest/"summary.json"))
            self.assertEqual((folder/"effects.csv").read_bytes(),(dest/"effects.csv").read_bytes())
        summary = read_json(folder/"summary.json")
        self.assertEqual(summary["passes"],590)
        self.assertEqual(summary["full_blocks"],30)
        self.assertEqual(summary["max_recovery_error"],0)

    def test_extra_digit_control(self):
        digits = read_json(ROOT/"report-data/e5/numbers.json")
        self.assertTrue(digits["post_hoc"])
        rows = [r for r in digits["conditions"] if r["family"]=="MATH-04"]
        self.assertEqual([r["best_digit"] for r in rows],[6,6,6,4,4,6,6,6,6])
        for row in rows:
            self.assertEqual(row["best_id"],digits["digits"][row["best_digit"]])
