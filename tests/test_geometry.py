import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from medical_vlm_toolkit import check_grid, check_nifti_grids

try:
    import nibabel as nib
except ImportError:
    nib = None


class TestGrids(unittest.TestCase):
    def test_same_affine(self):
        self.assertEqual(check_grid((5, 4, 3), np.eye(4), (5, 4, 3), np.eye(4)), 0)

    def test_translation_and_flip(self):
        shape = (1, 4, 3)
        a = np.eye(4)
        a[0, 3] = 0.03
        with self.assertRaisesRegex(ValueError, "offset"):
            check_grid(shape, np.eye(4), shape, a)
        self.assertAlmostEqual(check_grid(shape, np.eye(4), shape, a, tolerance_mm=0.1), 0.03)
        with self.assertRaises(ValueError):
            check_grid(shape, np.eye(4), shape, np.diag([-1, 1, 1, 1]))

    def test_shape_and_transform(self):
        shape = (3, 2, 1)
        with self.assertRaises(ValueError):
            check_grid(shape, np.eye(4), (1, 2, 3), np.eye(4))
        with self.assertRaises(ValueError):
            check_grid(shape, np.eye(4), shape, np.diag([0, 1, 1, 1]))


@unittest.skipIf(nib is None, "Install the nifti extra to test file headers")
class TestHeaders(unittest.TestCase):
    def test_physical_units(self):
        with TemporaryDirectory() as directory:
            def save(unit, scale):
                path = Path(directory) / (unit + ".nii.gz")
                data = np.zeros((3, 4, 5), dtype=np.uint8)
                image = nib.Nifti1Image(data, np.diag([scale, scale, scale, 1]))
                image.header.set_xyzt_units(unit)
                nib.save(image, path)
                return path
            reference = save("mm", 1)
            self.assertLess(check_nifti_grids(reference, save("meter", 0.001)), 1e-5)
            with self.assertRaisesRegex(ValueError, "unit"):
                check_nifti_grids(reference, save("unknown", 1))
