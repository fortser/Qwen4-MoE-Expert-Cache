"""Offline E2 checks. Fixtures include checkpointed and partially untraced prompts."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import qwen4_pilot as pilot
import qwen4_pilot_report as report
from qwen4_specialization import Trace


def block(n):
    return [(i, tuple(range(8))*n) for i in range(39)]


FINAL = [(39, tuple(range(8)))]
EMPTY = block(2) + FINAL
STEP = block(1) + FINAL


def trace(widths, steps):
    prefill = [record for width in widths if width <= 32 for record in block(width)]
    return Trace("MCT1", {}, [], EMPTY + prefill + FINAL + STEP*steps)


def log(n):
    return f"cached n_tokens = {n}, memory_seq_rm [{n}, end)\n"


class PilotTests(unittest.TestCase):
    def test_design(self):
        corpus = pilot.make_corpus()
        jobs = pilot.schedule(corpus)
        self.assertEqual((len(corpus), len(jobs)), (24, 32))
        self.assertEqual(len({j["prompt_sha256"] for _,j in jobs[:24]}), 24)
        for i in range(0, 24, 3):
            base, form, operation = [j for _,j in jobs[i:i+3]]
            self.assertEqual(base["operation"], form["operation"])
            self.assertEqual(base["format"], operation["format"])
            self.assertEqual(base["cluster_id"], operation["cluster_id"])
        self.assertEqual([j for _,j in jobs[24:]], [corpus[k] for k in pilot.PILOT["repeat_twice"]]*2)

    def test_one_token_and_stop(self):
        widths = pilot.prompt_blocks(log(0)+log(13)+log(36), 40)
        self.assertEqual(widths, [13, 23, 4])
        for steps in [0, 1]:
            row = dict(input=40, output=steps+1)
            self.assertEqual(pilot.decode(trace(widths, steps), EMPTY, row, widths), STEP*steps)

    def test_large_prefill_invisible(self):
        widths = pilot.prompt_blocks(log(0)+log(13)+log(139)+"large batches: 1 ubatches", 143)
        self.assertEqual(widths, [13,126,4])
        row = dict(input=143, output=113)
        self.assertEqual(len(pilot.decode(trace(widths, 112), EMPTY, row, widths)), 4480)
        with self.assertRaises(ValueError):
            pilot.decode(trace(widths, 113), EMPTY, row, widths)

    def test_threshold_and_bad_log(self):
        widths = pilot.prompt_blocks(log(0)+log(32)+log(65)+"large batches: 1 ubatches", 69)
        self.assertEqual(widths, [32,33,4])
        for text in (log(0)+log(32)+log(65), log(13), log(0)+log(18)+log(18), ""):
            with self.subTest(text=text), self.assertRaises(ValueError):
                pilot.prompt_blocks(text, 69)

    def test_shifted_prefix(self):
        widths = [13, 23, 4]
        for index in (0, 41, 117, 157):
            data = trace(widths, 2)
            data.records[index] = (0, tuple(range(8)))
            with self.subTest(index=index), self.assertRaises(ValueError):
                pilot.decode(data, EMPTY, dict(input=40, output=3), widths)

    def test_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            key = dict(load_id="example", request_id="example")
            pilot.write_events(out, key, STEP, 119)
            path = out/"events/example.jsonl.gz"
            report.verify_events(path, key, STEP, 119)
            with self.assertRaises(ValueError):
                report.verify_events(path, key, STEP, 118)

    def test_gini_with_zeros(self):
        self.assertAlmostEqual(report.gini([1]*256), 0)
        self.assertAlmostEqual(report.gini([1]+[0]*255), 255/256)
        with self.assertRaises(ValueError):
            report.gini([0]*256)

    def test_lookup_counters_exclude_probe(self):
        probe = [(0, tuple(range(8))*2)]
        calls = probe + block(3)
        metrics = dict(timings=dict(moe_cache_hits=12, moe_cache_misses=300),
                       delta=dict(moe_cache_hits_total=12, moe_cache_misses_total=308))
        self.assertEqual(report.verify_lookups(calls, probe, metrics), 312)
        metrics["delta"]["moe_cache_misses_total"] = 300
        with self.assertRaises(ValueError):
            report.verify_lookups(calls, probe, metrics)

    def test_transfer_holds_out_whole_family(self):
        a = Counter({(layer, i):1 for layer in range(40) for i in range(8)})
        b = Counter({(layer, i):1 for layer in range(40) for i in range(248, 256)})
        result = report.transfer({"A":[a]*3, "B":[b]*3})
        self.assertEqual(result["coverage"]["8"]["mean"], 0)
        self.assertAlmostEqual(result["mean_layer_gini"], 1-16/256)

    def test_adaptive_budget(self):
        scores = Counter({(i,e):40-i for i in range(40) for e in range(256)})
        sets = dict(report.budget_sets(scores, report.ranking(scores)))
        adaptive = sets["adaptive32"]
        self.assertEqual(len(set(adaptive)), 32*40)
        self.assertLessEqual(max(Counter(i for i,_ in adaptive).values()), 64)
        for group in report.GROUPS:
            self.assertEqual(sum(i in group for i,_ in adaptive), len(group)*32)
