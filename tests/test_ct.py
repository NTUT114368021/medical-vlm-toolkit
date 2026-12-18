import unittest

import numpy as np

from medical_vlm_toolkit import SlabPlan, window_hu


class TestWindowing(unittest.TestCase):
    def test_channels_and_rounding(self):
        x = np.array([-100, 0, 100, 200])
        y = window_hu(x, [(-100, 100), (0, 200)], uint8=True)
        self.assertEqual(y.dtype, np.uint8)
        np.testing.assert_array_equal(y, [[0, 0], [128, 0], [255, 128], [255, 255]])
        np.testing.assert_array_equal(x, [-100, 0, 100, 200])

    def test_invalid_values_and_windows(self):
        for intervals in ([], [(2, 2)], [(3, 1)], [(-np.inf, 1)], [(1, 2, 3)]):
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                window_hu([10], intervals)
        with self.assertRaises(ValueError):
            window_hu([np.nan], [(0, 10)])


class TestSlabs(unittest.TestCase):
    def test_round_trip(self):
        for depth in (1, 65, 128, 129, 223, 224, 225, 449):
            with self.subTest(depth=depth):
                x = np.arange(depth * 6).reshape(depth, 2, 3)
                plan = SlabPlan(depth)
                self.assertTrue(all(a % 16 == 0 for a in plan.starts))
                self.assertEqual(plan.starts[-1] + plan.size, plan.padded_depth)
                np.testing.assert_allclose(plan.stitch(plan.split(x)), x)

    def test_alignment_and_cropping_at_feature_scale(self):
        for depth in (11, 141, 319, 530):
            plan = SlabPlan(depth)
            for stride in (8, 16):
                blocks = (x[::stride] for x in plan.split(np.arange(depth)))
                np.testing.assert_allclose(plan.stitch(blocks, stride=stride),
                                           np.arange(0, depth, stride))

    def test_overlap_blends_at_center(self):
        plan = SlabPlan(6, size=4, overlap=2, alignment=1)
        actual = plan.stitch([np.zeros(4), np.ones(4)])
        np.testing.assert_allclose(actual, [0, 0, 1/3, 2/3, 1, 1])

    def test_rejects_invalid_plans_and_blocks(self):
        for args in ((0,), (130, 129), (130, 128, 128), (130, 128, 33)):
            with self.assertRaises(ValueError):
                SlabPlan(*args)
        plan = SlabPlan(128)
        for blocks in ([], [np.ones(128)] * 2, [np.ones(127)], [np.full(128, np.nan)]):
            with self.assertRaises(ValueError):
                plan.stitch(blocks)
        with self.assertRaises(ValueError):
            plan.stitch([np.ones(128)], stride=3)
