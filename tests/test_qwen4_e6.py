import struct
import tempfile
import unittest
from pathlib import Path

import qwen4_e6 as e6


def snapshot(width, keys):
    slots = sum(e6.SLOTS)
    return struct.pack(f"<q{slots}i", width, *keys, *([-1] * (slots - len(keys))))


class Admission(unittest.TestCase):
    def test_profile_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            items = e6.profiles(folder)
            self.assertFalse(items["P0"][2])
            self.assertTrue(items["edge"][2].isdisjoint(items["inner"][2]))
            for name in e6.POLICIES:
                self.assertEqual(e6.profile_bytes(items[name][2]), 5347737600)
            bad = folder / "bad.csv"
            for text in ("0,256\n", "40,2\n", "0,2\n0,2\n", "-1,0\n"):
                bad.write_text(text)
                with self.assertRaises(ValueError):
                    e6.pi.read_profile(bad, e6.SCHEMA)

    def test_phase_boundary_and_reload(self):
        frames = [snapshot(0, []), snapshot(13, [0]), snapshot(45, [1]), snapshot(0, [2]),
                  snapshot(1, [2]), snapshot(1, [3]), snapshot(0, [0])]
        data = b"".join(frames)
        result = e6.overlaps(data, {(0, 0)}, dict(input=58, output=3))
        self.assertEqual(result["ready"]["common"], 1)
        self.assertEqual(result["decode_0"]["common"], 0)
        self.assertEqual(result["end"]["common"], 1)
        for invalid in (data[:-1], b"".join(frames[:-1]), snapshot(2, []) + data,
                        snapshot(0, [0, 0]) + data, snapshot(0, [256 * 40]) + data):
            with self.assertRaises(ValueError):
                e6.overlaps(invalid, {(0, 0)}, dict(input=58, output=3))

    def test_order(self):
        blocks = e6.schedule()
        self.assertEqual(sum(len(order) for _, order in blocks), 46)
        for name in e6.POLICIES:
            self.assertEqual(sum(order == [name] for _, order in blocks), 2)
        for block, order in blocks[-6:]:
            self.assertEqual(len(set(order)), 4)
            self.assertIn("PG", order)
            self.assertIn("P0", order)
            self.assertIn(block.split("_")[1], order)

    def test_empty_control(self):
        def control(t):
            return dict(horizon_s=t, rows=[dict(quality=True)])
        blocks = [dict(stock=control(10), P0=control(t)) for t in (9, 10, 12)]
        self.assertEqual(e6.check_control(blocks), [.9, 1, 1.2])
        blocks[0]["P0"] = control(13)
        with self.assertRaises(ValueError):
            e6.check_control(blocks)

    def test_control_label(self):
        self.assertEqual(e6.control_choice("# Answer: A\n\nExplanation"), "A")
        self.assertEqual(e6.control_choice("**B**"), "B")
        for text in ("Answer: A or B", "Wrong\nA", "Answer: C", "A and B"):
            self.assertIsNone(e6.control_choice(text))
