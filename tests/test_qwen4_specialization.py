"""Offline regression tests for plan 38. Never load private prompts or the engine."""
import struct
import unittest

import qwen4_specialization as study


def header(owners=None, groups=None):
    owners = owners or {}
    groups = groups or [range(40)]
    version = b"MCT2" if owners else b"MCT1"
    data = struct.pack("<4s3I", version, 41, 8, len(groups))
    for layers in groups:
        data += struct.pack("<3I", 0, 256, len(layers))
        for layer in layers:
            data += struct.pack("<I", layer)
            if owners:
                data += struct.pack("<I", owners.get(layer, layer))
        data += struct.pack("<2d3QI3Q", 1, 1, 1024, 2048, 128, 3, 2, 3, 4)
    return data


def record(layer, ids=tuple(range(8)), top=8):
    return struct.pack("<3i", layer, top, len(ids)) + struct.pack(f"<{len(ids)}i", *ids)


STEP = b"".join(record(layer) for layer in range(40))


class TestTrace(unittest.TestCase):
    def test_published_code0(self):
        report = study.verify_code0()
        self.assertEqual((report["records"], report["decode_records"]), (1999, 1880))
        self.assertEqual((report["steps"], report["unique_pairs"]), (47, 3610))
        self.assertEqual((report["prefix_pairs"], report["prefix_covered"]), (2430, 7133))
        self.assertEqual((report["continuation_covered"], report["continuation_total"]), (5279, 7680))
        self.assertEqual(report["profile_pairs"], 2537)

    def test_truncated_and_trailing_bytes(self):
        data = header() + STEP
        for cut in (0, 4, 19, len(header()) - 1, len(header()) + 11, len(data) - 4, len(data) - 1):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                study.parse_mct(data[:cut])
        with self.assertRaises(ValueError):
            study.parse_mct(data + b"x")

    def test_invalid_geometry_and_owners(self):
        for data in (b"MCT9" + header()[4:], header(groups=[range(39)]),
                     header(groups=[range(39), [38]]), header({1: 40}), header({3: 2, 2: 1}),
                     header({19: 20}, [range(20), range(20, 40)])):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                study.parse_mct(data)

    def test_shared_owner_preserves_logical_layers(self):
        trace = study.parse_mct(header({1: 0}) + STEP)
        self.assertEqual(trace.layers[1], (0, 0))
        records = study.decode_window(trace, start_record=0, generated=2)
        self.assertEqual(len(study.frequencies(records)), 320)

    def test_bad_records(self):
        for bad in (record(-1), record(40), record(1, top=7), record(0, []),
                    record(0, range(9)), record(0, range(-1, 7)), record(0, range(249, 257)),
                    record(0, [0] * 8), struct.pack("<3i", 0, 8, -8),
                    struct.pack("<3i", 0, 8, 2147483640)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                study.parse_mct(header() + bad)

    def test_one_output_and_batched_prefill(self):
        prefill = record(0, list(range(8)) * 2)
        trace = study.parse_mct(header() + prefill)
        self.assertEqual(study.decode_window(trace, start_record=1, generated=1), [])
        for generated in (0, 2):
            with self.assertRaises(ValueError):
                study.decode_window(trace, start_record=1, generated=generated)
        self.assertEqual(study.parse_mct(header()).records, [])

    def test_shifted_missing_and_extra_pass(self):
        prefix = header() + record(39)
        for tail in (STEP[:-44], STEP[44:] + record(0), STEP * 2, b"",
                     record(1) + STEP[44:], record(0, list(range(8)) * 2) + STEP[44:]):
            trace = study.parse_mct(prefix + tail)
            with self.subTest(size=len(tail)), self.assertRaises(ValueError):
                study.decode_window(trace, start_record=1, generated=2)

    def test_tie_breaks(self):
        counts = study.frequencies([(0, (9, 1, 7, 7))])
        self.assertEqual(study.select_ids(counts, {0: 2}, tie_by_id=True), {(0, 7), (0, 1)})
        self.assertEqual(study.select_ids(counts, {0: 2}, tie_by_id=False), {(0, 7), (0, 9)})


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.plan = study.read_json(study.STUDY / "manifest.json")
        self.registry = study.read_json(study.STUDY / "closed.json")

    def test_registry_and_plan(self):
        study.verify_protocol(self.plan, self.registry)

    def test_duplicate_closed_prompt(self):
        first, second, *_ = self.registry["families"].values()
        second["variants"]["base"] = first["variants"]["base"]
        with self.assertRaisesRegex(ValueError, "Дубликаты"):
            study.verify_protocol(self.plan, self.registry)

    def test_unknown_repeat(self):
        self.plan["pilot"]["repeat_twice"][0] = "unknown"
        with self.assertRaisesRegex(ValueError, "пилота"):
            study.verify_protocol(self.plan, self.registry)
