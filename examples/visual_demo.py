"""Render synthetic README figures without reading scans, masks or model outputs."""

import argparse
from pathlib import Path

import numpy as np

from medical_vlm_toolkit import SlabPlan, window_hu


INK = "#102b40"
MUTED = "#476376"
TEAL = "#007869"
ORANGE = "#bb4b1a"
BLUE = "#2a5bb2"
WINDOWS = [(-1000, 1200), (-200, 200), (-100, 500), (0, 1000)]


def phantom():
    """A synthetic calibration disk with inserts of different intensities."""
    y, x = np.mgrid[-1:1:320j, -1:1:320j]
    radius = np.hypot(x, y)
    values = np.where(radius < 0.94, 30 + 55 * x, -1000)
    values[(radius > 0.87) & (radius < 0.92)] = 240
    # Ordered clockwise from the top, each disk has a slightly brighter core.
    for angle, hu in zip(np.arange(8) * np.pi / 4, [-800, -140, -40, 50, 140, 300, 540, 820]):
        r = np.hypot(x - 0.63 * np.sin(angle), y + 0.63 * np.cos(angle))
        values[r < 0.18] = hu
        values[r < 0.09] = hu + 90
    values[radius < 0.32] = -85
    for i, level in enumerate([10, 65, 120, 175, 230]):
        values[(abs(x - (i - 2) * 0.1) < 0.034) & (abs(y) < 0.15)] = level
    return values + np.random.default_rng(7).normal(0, 9, values.shape)


def blending_example():
    """Inject the same known edge bias into each slab before comparing blends."""
    plan = SlabPlan(205)
    z = np.arange(plan.depth)[:, None]
    y = np.linspace(-1, 1, 48)
    signal = 0.15 + 0.07 * np.sin(z / 22 + y)
    signal += 0.63 * np.exp(-((y - 0.35 * np.sin(z / 19)) / 0.16) ** 2)
    signal += 0.25 * np.exp(-((y + 0.5 + 0.13 * np.sin(z / 11)) / 0.1) ** 2)
    blocks = []
    summed = np.zeros((plan.padded_depth, len(y)))
    counts = np.zeros((plan.padded_depth, 1))
    for start, block in zip(plan.starts, plan.split(signal), strict=True):
        # Simulate fading only on internal edges, not the outer volume boundaries.
        distance = np.arange(plan.size) if start else np.arange(plan.size)[::-1]
        faded = block * (1 - 0.7 * np.exp(-distance[:, None] / 9))
        blocks.append(faded)
        summed[start:start + plan.size] += faded
        counts[start:start + plan.size] += 1
    uniform = (summed / counts)[:plan.depth]
    blended = plan.stitch(blocks)
    overlap = np.flatnonzero(counts[:plan.depth, 0] > 1)
    return signal, uniform, blended, overlap


def chart(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
    ax.grid(axis="y", color="#d9e4ea", linewidth=0.8)
    ax.set_axisbelow(True)


def window_figure(plt):
    fig = plt.figure(figsize=(12, 6.5))
    fig.text(0.045, 0.925, "One slice, four intensity windows", size=21, weight="bold", color=INK)
    fig.text(0.045, 0.867, "Synthetic calibration disk  /  Identical input values in every panel",
             color=MUTED, size=12)
    colors = [MUTED, TEAL, BLUE, ORANGE]
    panels = window_hu(phantom(), WINDOWS, uint8=True)
    levels = np.arange(-1000, 1201)
    curves = window_hu(levels, WINDOWS)
    plot = fig.add_axes([0.092, 0.115, 0.86, 0.205])
    for i, name in enumerate(["Wide reference", "Low range", "Mid range", "High range"]):
        left = 0.045 + i * 0.232
        fig.text(left, 0.79, name, size=13, color=colors[i], weight="bold")
        low, high = WINDOWS[i]
        fig.text(left, 0.745, f"{low} to {high} HU", size=11, color=MUTED)
        ax = fig.add_axes([left, 0.33, 0.214, 0.398])
        ax.imshow(panels[..., i], vmin=0, vmax=255, cmap="gray")
        ax.axis("off")
        plot.plot(levels, curves[:, i], color=colors[i], lw=2.4, ls="--" if i == 0 else "-")
    chart(plot)
    plot.set(xlim=(-1000, 1200), ylim=(-0.04, 1.04), yticks=[0, 0.5, 1],
             xticks=[-1000, -600, -200, 0, 200, 500, 800, 1000, 1200])
    plot.set_ylabel("Output", color=INK)
    plot.set_xlabel("Input intensity (HU)", color=INK)
    return fig


def blend_figure(plt):
    reference, uniform, blended, overlap = blending_example()
    fig = plt.figure(figsize=(12, 6.6))
    fig.text(0.045, 0.923, "Blending two overlapping slabs", size=21, weight="bold", color=INK)
    fig.text(0.045, 0.867, "Simulated edge fading  /  205 slices  /  Two 128-slice slabs  /  "
             f"{len(overlap)} shared slices", color=MUTED, size=12)
    line = fig.add_axes([0.255, 0.114, 0.695, 0.225])
    line.axvspan(overlap[0] - 0.5, overlap[-1] + 0.5, color="#e5f2f5", lw=0)
    for i, (label, array, color) in enumerate([
        ("Original signal", reference, INK),
        ("Equal weights", uniform, ORANGE),
        ("Center weights", blended, TEAL),
    ]):
        bottom = 0.678 - i * 0.157
        fig.text(0.045, bottom + 0.069, label, color=color, size=13, weight="bold")
        ax = fig.add_axes([0.255, bottom, 0.695, 0.135])
        ax.imshow(array.T, vmin=0, vmax=1, cmap="gray", aspect="auto", interpolation="nearest")
        ax.axis("off")
        for edge in [overlap[0] - 0.5, overlap[-1] + 0.5]:
            ax.axvline(edge, color="#99eaee", lw=1.25, ls="--")
        if i:
            error = np.abs(array - reference).mean(axis=1)
            fig.text(0.045, bottom + 0.027, f"Overlap MAE  {error[overlap].mean():.4f}",
                     size=11, color=MUTED)
            line.plot(error, color=color, lw=2.5, ls="--" if i == 1 else "-")
    chart(line)
    line.set_xlim(-0.5, len(reference) - 0.5)
    line.set_xticks([0, 40, overlap[0], overlap[-1], 165, len(reference) - 1])
    line.set_xlabel("Slice index", color=INK)
    fig.text(0.045, 0.225, "Mean absolute error", color=INK, size=12, weight="bold")
    fig.text(0.045, 0.18, "Per slice vs. original", color=MUTED, size=11)
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    directory = parser.parse_args().out
    directory.mkdir(parents=True, exist_ok=True)
    for name, render in [("hu-windows", window_figure), ("slab-blending", blend_figure)]:
        fig = render(plt)
        path = directory / f"{name}.png"
        fig.savefig(path, dpi=144, facecolor="white", metadata={"Software": "medical-vlm-toolkit"})
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
