"""Draws results/size_sweep.png from results/size_sweep.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
INK, MUTED, GRID_LINE = "#191919", "#666666", "#e6e6e6"
FAMILIES = {
    "dinov2_small": ("DINOv2 ViT-S/14, first 2 to 12 blocks", "#257de0"),
    "eva02_tiny": ("EVA-02 Tiny, first 3 to 12 blocks", "#f47230"),
}


def main():
    data = json.loads((RESULTS / "size_sweep.json").read_text())
    models = {m["id"]: m for m in data["models"]}
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True)
    for ax, size in zip(axes, ("small", "medium", "large")):
        for family, (label, color) in FAMILIES.items():
            line = [m for i, m in models.items() if i.startswith(family) and not i.endswith("int8")]
            x = [m["size_mb"] for m in line]
            y = [m["hit_rate_by_defect_size"][size] * 100 for m in line]
            ax.plot(x, y, color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=label)
        s = models["student"]
        ax.plot(s["size_mb"], s["hit_rate_by_defect_size"][size] * 100, "D", color="#00b894", ms=10, mec="white", mew=1.5, label="Distilled student")
        chance = data["chance_by_defect_size"][size] * 100
        ax.axhline(chance, color=MUTED, lw=1.5, ls=(0, (4, 3)))
        ax.annotate(f"Chance {chance:.0f}%", (24.5, chance), (0, 5), textcoords="offset points", ha="right", color=MUTED, fontsize=9)
        area = data["median_defect_area_percent"][size]
        ax.set_title(f"{size.capitalize()} defects (median {area:.2f}% of the photo)", fontsize=11, loc="left")
        ax.set(xlim=(0, 25), ylim=(0, 100), xlabel="8-bit ONNX size in MB")
        ax.grid(axis="y", color=GRID_LINE, lw=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID_LINE)
        ax.tick_params(length=0, colors=MUTED)
        ax.xaxis.label.set_color(MUTED)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    axes[0].set_ylabel("Hit rate", color=MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncols=3, frameon=False, bbox_to_anchor=(0.045, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(RESULTS / "size_sweep.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
