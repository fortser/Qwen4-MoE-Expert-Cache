import itertools
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean

import qwen4_corpus as corpus
import qwen4_e4 as e4
import qwen4_map as m
import qwen4_power as power
import qwen4_profiles as profiles
import qwen4_validation as validation
from qwen4_expert_cache import save, sha
from qwen4_specialization import ROOT, read_json


class ValidationCorpus(unittest.TestCase):
    def test_rounds_and_independence(self):
        jobs = e4.validation_jobs()
        self.assertEqual([r["category"] for r in jobs],m.CLASSES*8)
        self.assertEqual({r["split"] for r in jobs},{"validation"})
        self.assertEqual(len({r["cluster_id"] for r in jobs}),60)
        self.assertEqual(len({r["prompt_sha256"] for r in jobs}),80)
        self.assertTrue(all(r["rubric"] and r["family_id"]==r["cluster_id"] for r in jobs))
        public = m.p.read_json(m.p.STUDY/"closed.json")
        hashes = {h for f in public["families"].values() for h in f["variants"].values()}
        hashes.update(r["prompt_sha256"] for r in corpus.corpus())
        hashes.update(r["prompt_sha256"] for r in m.p.make_corpus().values())
        self.assertFalse(hashes.intersection(r["prompt_sha256"] for r in jobs))

    def test_single_factor(self):
        jobs = e4.validation_jobs()
        self.assertEqual(Counter(r["variant_id"] for r in jobs),
                         {"base":60,"format":10,"wording":10})
        for family in m.grouped(jobs).values():
            base = family[0]
            self.assertEqual(base["variant_id"],"base")
            self.assertLessEqual(len(family),2)
            for variant in family[1:]:
                self.assertEqual(variant["operation"]==base["operation"],variant["variant_id"]=="format")
                self.assertEqual(variant["format"]==base["format"],variant["variant_id"]=="wording")
                self.assertEqual(variant["prompt"].split("\n\n")[:2],base["prompt"].split("\n\n")[:2])


class ProfileSelection(unittest.TestCase):
    def test_snapshot_hash_does_not_override_expected_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ("corpus.jsonl","validated.jsonl","attempts.jsonl","preflight.json"):
                (run/name).write_bytes(b"")
            save(run/"manifest.json",dict(hashes={"preflight":sha(run/"preflight.json")},
                                          corpus_sha256=sha(run/"corpus.jsonl")))
            for n in (80,300):
                with self.assertRaisesRegex(ValueError,f"все {n} попыток"):
                    m.collect(run,run,n)

    def test_published_selection_against_counts(self):
        folder = ROOT/"report-data/e4"
        selection = read_json(folder/"selection.json")
        self.assertEqual(selection["profile_index_sha256"],sha(folder/"profiles/index.json"))
        index = read_json(folder/"profiles/index.json")
        by_hash = {}
        for cat,policies in index["profiles"].items():
            for item in policies.values():
                path = folder/"profiles"/item["file"]
                self.assertEqual(sha(path),item["sha256"])
                ids = [256*l+e for l,e in (map(int,line.split(",")) for line in path.read_text("ascii").splitlines())]
                profiles.validate_profile(ids)
                self.assertEqual(ids,sorted(ids))
                by_hash[item["sha256"]] = ids
            pick = selection["selected"][cat]
            self.assertEqual(pick["sha256"],policies[pick["policy"]]["sha256"])
        self.assertEqual(len(by_hash),index["distinct"])
        summary = read_json(folder/"summary.json")
        rows = m.read_counts(folder,e4.validation_jobs())
        self.assertEqual(sum(r["steps"] for r in rows)*320,summary["events"])
        for cat,policies in index["profiles"].items():
            families = m.grouped([r for r in rows if r["category"]==cat])
            scores = {}
            for name,item in policies.items():
                ids = by_hash[item["sha256"]]
                scores[name] = mean(mean(sum(r["full"][i] for i in ids)/sum(r["full"])
                                         for r in group) for group in families.values())
                self.assertAlmostEqual(scores[name],summary["classes"][cat]["scores"][name])
            self.assertEqual(validation.choose(scores),selection["selected"][cat]["policy"])

    def test_mixing_quota_and_overlap(self):
        pg = list(range(256))
        pd = list(range(8,256))+pg[:8]
        self.assertEqual(profiles.mix(pg,pd,0),pd[:64])
        self.assertEqual(profiles.mix(pg,pd,64),pg[:64])
        self.assertEqual(profiles.mix(pg,pd,16),pg[:64])
        self.assertEqual(profiles.mix(pg,pg[::-1],32),pg[:32]+pg[::-1][:32])

    def test_invalid_layer_and_duplicate(self):
        ids = [256*l+e for l in range(40) for e in range(64)]
        profiles.validate_profile(ids)
        for bad in (ids[:-1],ids[:-1]+[ids[0]],ids[:-1]+[256*40],ids[:-1]+[64]):
            with self.assertRaises(ValueError):
                profiles.validate_profile(bad)

    def test_tie_order_and_random_controls(self):
        scores = {k:.4 for k in profiles.POLICIES}
        scores["PR20261215"] = 1.
        self.assertEqual(validation.choose(scores),"PG")
        scores["PD"] = scores["PM50"] = .5
        self.assertEqual(validation.choose(scores),"PD")

    def test_complete_prefixes(self):
        row = dict(steps=31,counts=[[8,0],[0,23],[0,0]],full=[8,23])
        self.assertEqual(list(validation.prefixes(row)),[("full",31,[8,23]),("8",8,[8,0])])
        row.update(steps=32,counts=[[8,0],[0,24],[0,0]],full=[8,24])
        self.assertEqual(list(validation.prefixes(row))[-1],("32",32,[8,24]))
        self.assertEqual(validation.coverage([8,24],32,[0,1]),1/320)

    def test_stratified_bootstrap_and_permutation(self):
        self.assertEqual(validation.bootstrap([[1,1],[-1,-1]],40),[0,0])
        matrix = [dict(a=1,b=0),dict(a=0,b=1)]
        labels = ["a","b"]
        p = validation.permutation(matrix,labels,999)
        self.assertEqual(labels,["a","b"])
        self.assertEqual(p["observed"],1)
        self.assertAlmostEqual(p["shuffled"],.5,delta=.05)
        self.assertGreater(p["p"],0)

    def test_exact_sign_permutations(self):
        for diffs in ([],[0,0],[-3,1,1],[1,0,1,-2],[4,1,1,1,1,-1],[1]*9):
            outcomes = [sum(a*b for a,b in zip(diffs,signs))
                        for signs in itertools.product([-1,1],repeat=len(diffs))]
            for two in (False,True):
                key = abs if two else lambda x:x
                expected = sum(key(x)>=key(sum(diffs)) for x in outcomes)/len(outcomes)
                self.assertEqual(power.sign_p(diffs,two),expected)
        self.assertGreater(power.sign_p([1]*7,False),power.ALPHA)
        self.assertLess(power.sign_p([1]*8,False),power.ALPHA)
        self.assertLess(power.sign_p([1]*9,True),power.ALPHA)
