import unittest

import numpy as np

from examples.visual_demo import WINDOWS, blending_example, phantom
from medical_vlm_toolkit import window_hu


class TestVisualDemo(unittest.TestCase):
    def test_same_phantom_and_distinct_windows(self):
        disk = phantom()
        np.testing.assert_array_equal(disk, phantom())
        views = window_hu(disk, WINDOWS, uint8=True)
        self.assertEqual(views.shape, (*disk.shape, 4))
        for i in range(1, len(WINDOWS)):
            self.assertFalse(np.array_equal(views[..., 0], views[..., i]))

    def test_simulated_fading_in_overlap(self):
        signal, uniform, blended, overlap = blending_example()
        np.testing.assert_array_equal(overlap, np.arange(80, 128))
        self.assertEqual(blended.shape, signal.shape)
        outside = np.delete(np.arange(len(signal)), overlap)
        np.testing.assert_allclose(uniform[outside], blended[outside], atol=1e-6)
        mean_error = np.abs(uniform[overlap] - signal[overlap]).mean()
        weighted_error = np.abs(blended[overlap] - signal[overlap]).mean()
        self.assertGreater(weighted_error, 0)
        self.assertLess(weighted_error, mean_error)
