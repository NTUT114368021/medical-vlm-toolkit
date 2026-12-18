import unittest

from medical_vlm_toolkit import exact_match, token_f1, weighted_jaccard


class TestMetrics(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(exact_match("  YES", "yes "), 1)
        self.assertEqual(exact_match("yes.", "yes"), 0)

    def test_repeated_tokens(self):
        self.assertAlmostEqual(token_f1("a A b", "a b b"), 2/3)
        self.assertEqual(token_f1("", ""), 1)
        self.assertEqual(token_f1("yes", ""), 0)

    def test_masks(self):
        self.assertAlmostEqual(weighted_jaccard([0, 0.5, 1], [0, 0.25, 1]), 1.25/1.5)
        self.assertEqual(weighted_jaccard([0], [0]), 0)
        for other in ([1.5], [float("nan")], [0, 1]):
            with self.assertRaises(ValueError):
                weighted_jaccard([0], other)
