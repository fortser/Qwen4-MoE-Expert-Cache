import unittest

from qwen4_pin_quotas import POLICIES, quota_pairs, schedule


class PinQuotaTests(unittest.TestCase):
    def test_redistribution_preserves_budget_in_each_group(self):
        groups = {0: 0, 1: 0, 2: 1, 3: 1}
        weight = {(0, 2): 9, (0, 1): 9, (1, 1): 3, (1, 2): 2,
                  (2, 1): 8, (2, 2): 1, (3, 1): 7, (3, 2): 6}
        uniform, allocated = quota_pairs(weight, 1, groups, [4, 5], [2, 3])
        self.assertEqual(uniform, [(0, 1), (1, 1), (2, 1), (3, 1)])
        self.assertEqual(allocated, [(0, 1), (0, 2), (2, 1), (3, 1)])
        with self.assertRaisesRegex(ValueError, "Нет резерва"):
            quota_pairs(weight, 1, groups, [3, 5], [2, 3])

    def test_timing_blocks_pair_every_policy_and_reverse_order(self):
        *diagnostics, first, second, third, fourth = schedule()
        self.assertEqual(len(diagnostics), 2)
        self.assertEqual(len({key for b in (first, second, third, fourth) for key in b["keys"]}), 12)
        for a, b in ((first, third), (second, fourth)):
            self.assertEqual(a["category"], b["category"])
            self.assertCountEqual(a["order"], POLICIES)
            self.assertEqual(a["order"], b["order"][::-1])


if __name__ == "__main__":
    unittest.main()
