import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import qwen4_expert_transfer as study
import qwen4_expert_transfer_report as report


class ExpertTransferTests(unittest.TestCase):
    def test_same_tasks_and_counterfactuals(self):
        jobs = study.jobs()
        keys = []
        for block in study.schedule():
            self.assertCountEqual(block["order"], ("P0", "PD", "PG", "PR", "PW"))
            self.assertEqual(block["profiles"]["PD"], block["category"])
            self.assertNotEqual(block["profiles"]["PW"], block["category"])
            self.assertTrue(all(jobs[key]["category"] == block["category"] for key in block["keys"]))
            keys.extend(block["keys"])
        self.assertCountEqual(keys, jobs.keys())

    def test_coverage_counts_repeated_choices(self):
        steps = [(0, range(8)), (0, range(1, 9))]
        values = report.coverage(steps, {"one": {(0, 1)}, "two": {(0, 0), (0, 8)}})
        self.assertEqual(values, {"one": 2/16, "two": 2/16})

    def test_lost_id_does_not_recover_continuity_on_reload(self):
        records = [(layer, range(8)) for layer in range(40)]*2
        full = {(layer, expert) for layer in range(40) for expert in range(8)}
        initial = {(0, 0), (0, 1)}
        before = full-{(0, 1)}
        frames = [(13, initial), (1, before), (1, full)]
        result = report.compare_frames(frames, full, initial, records)
        self.assertEqual(result["mismatches"], 0)
        self.assertEqual(result["windows"][0]["distinct_used_to_end"], 1)
        self.assertEqual(result["windows"][0]["hits_if_aligned"], 639)
        off = report.compare_frames(frames, full | {(0, 10)}, initial, records)
        self.assertIsNone(off["windows"][0]["hits_if_aligned"])

    def test_strict_types_and_duplicates(self):
        self.assertTrue(report.strict_json('{"n":1}', {"n": 1}))
        self.assertFalse(report.strict_json('{"n":true}', {"n": 1}))
        self.assertFalse(report.strict_json('{"n":2,"n":1}', {"n": 1}))

    def test_key_returned_to_another_slot_loses_original_copy_status(self):
        frame = struct.Struct("<q3i")
        snapshots = [(2, 5, 6, -1), (13, 5, 6, -1), (0, 5, 9, 6), (1, 5, 6, 9), (0, 5, 6, 9)]
        raw = b"".join(frame.pack(*row) for row in snapshots)
        records = [(layer, range(8)) for layer in range(40)]
        stats = report.stable_slots(raw, frame.size, 1, records, slots=3)
        self.assertEqual(stats["prefill"][0]["same_slots"], 2)
        self.assertEqual(stats["decode"][0]["same_slots"], 1)
        self.assertEqual(stats["distinct_requested_while_stable"], 1)

    def test_misses_count_lost_hits_in_both_directions(self):
        records = [(layer, range(8)) for layer in range(40)]
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("P0", "PD"):
                folder = Path(tmp)/mode
                folder.mkdir()
                (folder/"slots.bin").write_bytes(mode.encode())
            with patch.object(report.e6, "slot_frames", side_effect=[
                    [(1, {(0, 0), (0, 1)})], [(1, {(0, 1), (0, 2), (0, 3)})]]):
                values = report.compare_misses(Path(tmp), records, {(0, 1), (0, 2)})
        self.assertEqual(values["miss_to_hit"], 2)
        self.assertEqual(values["hit_to_miss"], 1)
        self.assertEqual(values["baseline_misses_in_profile"], 1)
        self.assertEqual(values["choices"], 320)

    def test_traffic_includes_warm_import_once(self):
        load = dict(small_uploaded_mib=50, bulk_uploaded_mib=20, imported_mib=10)
        self.assertEqual(report.traffic_mib(load), 80)
