"""Run from the repository root: python -m examples.synthetic_demo."""

import numpy as np

from medical_vlm_toolkit import SlabPlan, check_grid, exact_match, token_f1, window_hu


def main():
    # Procedural values only. These intervals are illustrative, not clinical.
    volume = np.linspace(-300, 900, 205 * 8 * 8, dtype=np.float32).reshape(205, 8, 8)
    check_grid(volume.shape, np.eye(4), volume.shape, np.eye(4))
    plan = SlabPlan(depth=volume.shape[0])
    windows = [(-200, 200), (-100, 500), (0, 1000)]
    output = plan.stitch(window_hu(block, windows) for block in plan.split(volume))
    np.testing.assert_allclose(output, window_hu(volume, windows), atol=1e-6)
    print("Slab starts:", plan.starts, "padded depth:", plan.padded_depth)
    print("Stitched D,H,W,C:", output.shape)
    print("Exact match:", exact_match("Yes", "yes"))
    print("Token F1:", token_f1("left chamber", "left heart chamber"))


if __name__ == "__main__":
    main()
