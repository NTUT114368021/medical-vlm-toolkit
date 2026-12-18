"""Check voxel grids without reading scan intensities or modifying a header."""

from itertools import product

import numpy as np


def check_grid(shape, affine_mm, other_shape, other_affine_mm, *, tolerance_mm=0.01):
    """Return the maximum corner offset in mm, raising if the grids disagree.

    Affines must map voxel centers to the same world frame in millimeters.
    This is not an anatomical registration or a patient identity check.
    """
    shape, other_shape = tuple(shape), tuple(other_shape)
    if len(shape) != 3 or shape != other_shape or min(shape) < 1:
        raise ValueError("Expected matching nonempty 3D shapes")
    if not np.isfinite(tolerance_mm) or tolerance_mm < 0:
        raise ValueError("Tolerance must be nonnegative and finite")
    matrices = []
    for affine in (affine_mm, other_affine_mm):
        a = np.asarray(affine, dtype=np.float64)
        if a.shape != (4, 4) or not np.isfinite(a).all():
            raise ValueError("Expected finite 4x4 affines")
        if not np.allclose(a[3], [0, 0, 0, 1]) or np.linalg.matrix_rank(a[:3, :3]) != 3:
            raise ValueError("Invalid or singular affine")
        matrices.append(a)
    # Voxel boundaries also catch orientation changes on single-slice axes.
    corners = np.asarray(list(product(*[(-0.5, n - 0.5) for n in shape], [1])))
    delta = corners @ (matrices[0] - matrices[1])[:3].T
    worst = float(np.linalg.norm(delta, axis=1).max())
    if not np.isfinite(worst) or worst > tolerance_mm:
        raise ValueError(f"Maximum grid offset {worst:.6g} mm exceeds tolerance")
    return worst


def check_nifti_grids(image_path, mask_path, *, tolerance_mm=0.01):
    """Check NIfTI grids using the selected affine, failing on unknown units."""
    import nibabel as nib

    def grid(path):
        img = nib.load(path)
        units = img.header.get_xyzt_units()[0]
        scales = {"meter": 1000.0, "mm": 1.0, "micron": 0.001}
        if units not in scales:
            raise ValueError("Missing or unsupported NIfTI spatial unit")
        if not (int(img.header["sform_code"]) or int(img.header["qform_code"])):
            raise ValueError("No declared spatial transform")
        affine = np.array(img.affine, dtype=np.float64, copy=True)
        affine[:3] *= scales[units]
        return img.shape, affine

    return check_grid(*grid(image_path), *grid(mask_path), tolerance_mm=tolerance_mm)
