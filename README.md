# Medical VLM Toolkit

Use one CT volume to produce windowed channels, run a model on overlapping
slabs, and stitch its features back together without resampling the entire
depth axis. The toolkit also includes grid checks, baseline VQA and mask
metrics, and a memory-conscious loss for causal language models.

This is a research utility library, not a diagnostic system or a pretrained
model. All examples and test fixtures are synthetic.

## Visual examples

### HU windowing

![A synthetic disk in four HU windows with their input-to-output curves](docs/figures/hu-windows.png)

Compare the five bars in the center with the bright disks on the left.
The low window separates the bars, but clips both bright inserts to white.
The high window reveals the brighter cores. The curves show why: values
outside each window map to the same black or white endpoint.

### Depth blending

![Equal and center-weighted slab blends compared with a known synthetic signal](docs/figures/slab-blending.png)

The dashed lines enclose slices 80 through 127. Two overlapping slabs share
those 48 slices. We deliberately dim the internal edges of both slabs, then
compare equal averaging with the toolkit's triangular weighting. The error
plot compares each reconstruction with the original signal. This illustrates
one simulated failure mode, not an accuracy result on scans or a trained model.

To reproduce both figures from the checkout, without patient data or downloads
of model weights:

```bash
python -m pip install ".[visual]"
python -m examples.visual_demo --out build/figures
```

Omit `--out` to regenerate the checked-in images under `docs/figures/`.

## Quick start

Python 3.10+ and NumPy are sufficient for the demo. In a local checkout:

```bash
python -m pip install .
python -m examples.synthetic_demo
python -m unittest discover -s tests -v
```

Expected demo output:

```text
Slab starts: (0, 80) padded depth: 208
Stitched D,H,W,C: (205, 8, 8, 3)
Exact match: 1.0
Token F1: 0.8
```

For file-based NIfTI header checks and PyTorch losses, install the optional
dependencies. Tests for missing extras are skipped.

```bash
python -m pip install ".[nifti,training]"
```

## CT processing

```python
import numpy as np
from medical_vlm_toolkit import SlabPlan, window_hu

# Synthetic HU values in depth, height, width order.
ct = np.linspace(-300, 900, 205 * 8 * 8, dtype=np.float32).reshape(205, 8, 8)
plan = SlabPlan(depth=len(ct), size=128, overlap=32, alignment=16)
bounds = [(-200, 200), (-100, 500), (0, 1000)]
blocks = (window_hu(slab, bounds) for slab in plan.split(ct))
channels = plan.stitch(blocks)
assert channels.shape == (205, 8, 8, 3)
```

- Supply values **already converted to HU**. Bounds are inclusive low/high
  endpoints, not center/width. The example values are illustrative. The output
  is channel-last, float32 in [0, 1], or uint8 in [0, 255] with `uint8=True`.
- The first axis must be depth. NIfTI storage axes are not necessarily
  depth-first. Inspect the affine and reorder image and mask consistently.
- Slab starts are aligned to the requested input grid. Short inputs and
  trailing gaps use edge replication. Overlap is a minimum, not a fixed step.
- To stitch model features, return one depth-first block per slab with the
  same spatial dimensions and ordering. Use `stride=8` for an encoder that
  emits one aligned depth cell per eight input slices. The output contains
  `ceil(original_depth / stride)` cells. Weighted overlap reduces boundary
  discontinuities; it cannot reconstruct information lost by the encoder.

## Geometry, evaluation and training

| Function | Scope |
| --- | --- |
| `check_grid(shape_a, affine_a, shape_b, affine_b)` | Compare matching 3D grids in a shared millimeter world frame. Return the largest corner displacement or raise above tolerance (default 0.01 mm). |
| `check_nifti_grids(image_path, mask_path)` | Use NiBabel's selected affine. Normalize known units and reject missing spatial units or transforms. Does not examine voxel content, confirm patient identity or guarantee anatomical alignment. |
| `exact_match(prediction, reference)` | Case-insensitive comparison after trimming surrounding whitespace. |
| `token_f1(prediction, reference)` | Whitespace token overlap with multiplicity. Two empty texts score 1. Use a separate tokenizer for unsegmented languages. Neither text metric measures clinical correctness. |
| `weighted_jaccard(a, b)` | Sum of elementwise minima divided by the sum of maxima for same-shape [0, 1] masks. Two empty supports score 0. |
| `training.answer_only_loss` | PyTorch causal cross-entropy on answer tokens only. No dependency on a particular model, tokenizer or adapter implementation. |

```python
import torch
from medical_vlm_toolkit.training import answer_only_loss

head = torch.nn.Linear(8, 16)
hidden = torch.randn(1, 5, 8, requires_grad=True)
labels = torch.tensor([[-100, -100, 3, 7, 1]])
loss = answer_only_loss(head, hidden, labels, chunk_size=2)
loss.backward()
```

Use unshifted labels and mark prompts, image slots and padding with -100.
The helper shifts once and averages over supervised tokens, not samples.
It checkpoints projection chunks during training. Pass a deterministic head
that includes any model-specific logit transformation you need.
This helper does not apply LoRA, patch a model, or implement a training loop.

## Automated checks

[Toolkit tests](.github/workflows/tests.yml) runs on pushes, pull requests
and manual dispatch. The Python 3.10 job checks the NumPy-only installation.
Python 3.12 also exercises NIfTI headers, CPU PyTorch gradients and headless
rendering. The workflow uses synthetic inputs only and does not publish packages.

## Data boundary

Use only synthetic, reproducible inputs for examples, tests and bug reports.
Do not commit scans, masks, clinical reports, model weights, credentials,
private paths, feature caches or patient-level results. Inspect every staged
diff even when ignore rules are in place.

## License

Released under the [MIT License](LICENSE).
