"""How small can the feature network get before defects are missed?

Compares DINOv2 ViT-S/14 and EVA-02 Tiny cut off after n blocks with the distilled student.
Nothing is trained here.

    uv run python src/size_sweep.py --data data/visa
"""

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from distill_patch import VAL_CATEGORIES
from export_patch_onnx import export_and_verify
from fewshot_eval import DEVICE, TEST_CATEGORIES, Cnn, OnnxModel, defect_patches, extract, load_category, score
from patch_student import EvaPatchStudent

ROOT = Path(__file__).resolve().parent.parent
DEPTHS = {"dinov2_small": (2, 3, 4, 6, 8, 10, 12), "eva02_tiny": (3, 6, 9, 12)}
SIZES = ("small", "medium", "large")
N_BOOT = 2000


class Depths(nn.Module):
    """Patch features after several depths in one pass, [B, depths, 1024, D]."""

    def __init__(self, name):
        super().__init__()
        timm_name = {
            "dinov2_small": "vit_small_patch14_dinov2.lvd142m",
            "eva02_tiny": "eva02_tiny_patch14_336.mim_in22k_ft_in1k",
        }[name]
        self.net = timm.create_model(timm_name, pretrained=True, img_size=448, num_classes=0)
        self.indices = [n - 1 for n in DEPTHS[name]]

    def forward(self, x):
        feats = self.net.forward_intermediates(
            x, indices=self.indices, norm=True, output_fmt="NLC", intermediates_only=True
        )
        return F.normalize(torch.stack(feats, dim=1), dim=-1)


class CutDino(nn.Module):
    def __init__(self, n_blocks):
        super().__init__()
        self.net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=448)
        self.net.blocks = self.net.blocks[:n_blocks]

    def forward(self, x):
        return F.normalize(self.net.forward_features(x)[:, 1:], dim=-1)


def onnx_size(name, n_blocks, out_dir):
    """Size in MB of the 8-bit ONNX export."""
    path = out_dir / (f"{name}_{n_blocks}.onnx" if n_blocks else f"{name}.onnx")
    if not path.exists():
        if name == "dinov2_small":
            model = CutDino(n_blocks)
        elif name == "eva02_tiny":
            model = EvaPatchStudent(n_blocks=n_blocks)
            model.proj = nn.Identity()
        else:
            model = Cnn(name)
        export_and_verify(model, path)
    return path.stat().st_size / 1e6


def wins(scores, n_normal):
    """Share of draws in which damaged photo j scores above intact photo i. The mean is the ROC-AUC."""
    normal, defect = scores[:, :n_normal, None], scores[:, None, n_normal:]
    return ((defect > normal) + 0.5 * (defect == normal)).mean(axis=0)


def bootstrap(photo_results, seed=0):
    """Resampled mean ROC-AUC and hit rate over categories. The same seed resamples the same photos."""
    rng = np.random.default_rng(seed)
    out = np.zeros((N_BOOT, 2))
    for b in range(N_BOOT):
        per_category = []
        for win, hit in photo_results:
            i = rng.integers(0, win.shape[0], win.shape[0])
            j = rng.integers(0, win.shape[1], win.shape[1])
            per_category.append((win[np.ix_(i, j)].mean(), np.nanmean(hit[j])))
        out[b] = np.mean(per_category, axis=0)
    return out


def summary(photo_results):
    point = np.mean([(w.mean(), np.nanmean(h)) for w, h in photo_results], axis=0)
    lo, hi = np.percentile(bootstrap(photo_results), (2.5, 97.5), axis=0)
    return {
        "auc": round(float(point[0]), 4),
        "auc_ci95": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
        "hit_rate": round(float(point[1]), 4),
        "hit_rate_ci95": [round(float(lo[1]), 4), round(float(hi[1]), 4)],
    }


def paired_difference(a, b):
    diff = bootstrap(a) - bootstrap(b)
    point = np.mean([(wa.mean() - wb.mean(), np.nanmean(ha) - np.nanmean(hb)) for (wa, ha), (wb, hb) in zip(a, b)], 0)
    lo, hi = np.percentile(diff, (2.5, 97.5), axis=0)
    return {
        m: {"difference": round(float(point[i]), 4), "ci95": [round(float(lo[i]), 4), round(float(hi[i]), 4)]}
        for i, m in enumerate(("auc", "hit_rate"))
    }


def size_groups(areas):
    """0, 1 or 2 for the smallest, middle and largest third. -1 where no defect is visible."""
    areas = np.asarray(areas, dtype=float)
    visible = areas > 0
    cuts = np.quantile(areas[visible], (1 / 3, 2 / 3))
    return np.where(visible, np.searchsorted(cuts, areas), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/size_sweep.json")
    ap.add_argument("--onnx-dir", type=Path, default=ROOT / "data/size_sweep")
    args = ap.parse_args()
    cnn = "mobilenetv3_small_100"
    # The student is an 8-bit model, so its closest competitors are measured in 8 bit too
    int8 = ["eva02_tiny_3", "eva02_tiny_6", "eva02_tiny_9", "dinov2_small_4", cnn]

    models = [
        {"id": f"{name}_{n}", "blocks": n, "size_mb": onnx_size(name, n, args.onnx_dir)}
        for name, depths in DEPTHS.items()
        for n in depths
    ]
    models.append({"id": cnn, "size_mb": onnx_size(cnn, 0, args.onnx_dir)})
    student = ROOT / "web/public/model/student.onnx"
    models.append({"id": "student", "blocks": 9, "size_mb": student.stat().st_size / 1e6})
    models += [{"id": f"{i}_int8", "size_mb": (args.onnx_dir / f"{i}.onnx").stat().st_size / 1e6} for i in int8]

    nets = {name: Depths(name).eval().to(DEVICE) for name in DEPTHS}
    single = {cnn: Cnn(cnn).eval().to(DEVICE), "student": OnnxModel(student)}
    single |= {f"{i}_int8": OnnxModel(args.onnx_dir / f"{i}.onnx") for i in int8}

    categories = TEST_CATEGORIES + VAL_CATEGORIES
    results = {m["id"]: {} for m in models}
    areas, chances = {}, {}
    for c in categories:
        support, test, n_normal, masks = load_category(args.data / c)
        areas[c] = [m.mean() for m in masks]
        chances[c] = np.array([defect_patches(m).mean() if m.any() else np.nan for m in masks])
        feats = {}
        for name, net in nets.items():
            f_support, f_test = extract(net, support), extract(net, test)
            for i, n in enumerate(DEPTHS[name]):
                feats[f"{name}_{n}"] = (f_support[:, i], f_test[:, i])
        for name, net in single.items():
            feats[name] = (extract(net, support), extract(net, test))
        for name, (f_support, f_test) in feats.items():
            scores, hits = score(f_support, f_test, n_normal, masks, k=10)
            results[name][c] = (wins(scores, n_normal), hits.mean(axis=0))
        print(c, {n: f"{r[c][0].mean():.3f}/{np.nanmean(r[c][1]):.0%}" for n, r in results.items()}, flush=True)

    # Thirds within each category, so that an easy or hard category does not decide what counts as small
    within = np.concatenate([size_groups(areas[c]) for c in categories])
    pooled = size_groups(np.concatenate([areas[c] for c in categories]))
    chance = np.concatenate([chances[c] for c in categories])

    def by_size(values, groups):
        return {s: round(float(np.nanmean(values[groups == i])), 4) for i, s in enumerate(SIZES)}

    for m in models:
        r = results[m["id"]]
        hits = np.concatenate([r[c][1] for c in categories])
        m["size_mb"] = round(m["size_mb"], 2)
        m["test"] = summary([r[c] for c in TEST_CATEGORIES])
        m["validation"] = summary([r[c] for c in VAL_CATEGORIES])
        m["per_category"] = {c: [round(float(r[c][0].mean()), 4), round(float(np.nanmean(r[c][1])), 4)] for c in categories}
        m["hit_rate_by_defect_size"] = by_size(hits, within)
        m["hit_rate_by_defect_size_pooled"] = by_size(hits, pooled)

    pick = lambda name, cats: [results[name][c] for c in cats]
    out = {
        "k": 10,
        "models": models,
        "student_minus": {
            other: {
                split: paired_difference(pick("student", cats), pick(other, cats))
                for split, cats in (("test", TEST_CATEGORIES), ("validation", VAL_CATEGORIES))
            }
            for other in ("eva02_tiny_3_int8", "eva02_tiny_6_int8", "eva02_tiny_9_int8", "eva02_tiny_9")
        },
        "chance_by_defect_size": by_size(chance, within),
        "chance_by_defect_size_pooled": by_size(chance, pooled),
        "median_defect_area_percent": {
            s: round(float(np.median(np.concatenate([areas[c] for c in categories])[within == i]) * 100), 3)
            for i, s in enumerate(SIZES)
        },
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["student_minus"]))


if __name__ == "__main__":
    main()
