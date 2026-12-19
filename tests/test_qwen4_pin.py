from collections import Counter
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import qwen4_pin as pin
import qwen4_pin_bench as bench
import qwen4_pin_build as build
import qwen4_pin_report as report


class PinTests(unittest.TestCase):
    def test_pi_does_not_autoselect_the_cuda_lab(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pin.pi, "RESULTS", Path(tmp)), \
                patch.object(pin.pi, "check_candidate", side_effect=lambda folder, revision: folder) as check:
            for directory in ("pin-lab", "second-lab", "ordinary"):
                folder = Path(tmp)/directory/"candidate"
                folder.mkdir(parents=True)
                (folder/"build.json").touch()
                if directory == "second-lab":
                    (folder/"pin-build.json").touch()
            self.assertEqual(pin.pi.find_candidate("cf15641df", None), Path(tmp)/"ordinary/candidate")
            check.assert_called_once()
            pin.pi.find_candidate("cf15641df", Path(tmp)/"pin-lab/candidate")
            check.assert_called_with(Path(tmp)/"pin-lab/candidate", "cf15641df")
    def test_displacement_is_matched_by_step(self):
        before = [{1, 2, 3}, {1, 6}]
        after = [{3, 6}, {2}]
        result = report.displacement(before, after, {1})
        self.assertEqual(result, dict(saved=4, added=2, net_saved=2, saved_in_list=2))
        with self.assertRaises(ValueError):
            report.displacement(before, after, {2})

    def test_equal_task_weights_and_tie(self):
        first = Counter({(layer, 1): 10 for layer in range(40)})
        second = Counter({(layer, 0): 2 for layer in range(40)})
        self.assertEqual(pin.select([(first, 10), (second, 2)], 1), [(i, 0) for i in range(40)])
        with self.assertRaises(ValueError):
            pin.select([(first, 10)], 2)

    def test_counterfactual_order(self):
        for order in pin.ORDERS:
            self.assertCountEqual(order, ["P0", "M", "MP", "F", "FP"])
        self.assertEqual(len({order[0] for order in pin.ORDERS}), 4)

    def test_cuda_clock_preserves_protected_ref(self):
        text = "            ref[s] = 1;\nactive && (uint32_t) pin[s] == epoch"
        update = build.cuda_patch(text)
        self.assertIn("if (ref[s] >= 0)", update)
        self.assertIn("ref[s] < 0 ||", update)
        with self.assertRaises(ValueError):
            build.cuda_patch(update)

    def test_every_snapshot_including_sync_must_retain_the_same_slot(self):
        size = sum(pin.e6.SLOTS)
        frame = struct.Struct(f"<q{size}i")
        keys = [3, 5]+[-1]*(size-2)
        pairs = {(0, 3), (0, 5)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"slots.bin"
            path.write_bytes(frame.pack(2, *keys)+frame.pack(1, *keys))
            self.assertEqual(bench.verify_protection(path.parent, pairs), 2)
            path.write_bytes(frame.pack(2, *keys)+frame.pack(0, 5, 3, *keys[2:])+frame.pack(1, *keys))
            with self.assertRaisesRegex(ValueError, "снимке 1"):
                bench.verify_protection(path.parent, pairs)
