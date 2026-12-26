"""Few-shot defect localization on VisA with simulated hand-held photos.

A model sees k normal photos, stores their patch features and scores each patch of a new
photo by its distance to the closest stored patch. Nothing is trained here.

    uv run python src/fewshot_eval.py --data data/visa --model teacher
    uv run python src/fewshot_eval.py --data data/visa --model mobilenetv3_small_100
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

TEST_CATEGORIES = ["cashew", "chewinggum", "fryum", "pipe_fryum"]
SIZE = 448
GRID = SIZE // 14
N_DRAWS = 3
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, dynamic_img_size=True)

    def forward(self, x):
        return F.normalize(self.net.forward_features(x)[:, 1:], dim=-1)


class Cnn(nn.Module):
    """Off-the-shelf timm CNN: strides 16 and 32 resampled to the teacher grid."""

    def __init__(self, name):
        super().__init__()
        self.net = timm.create_model(name, pretrained=True, features_only=True, out_indices=(2, 3))

    def forward(self, x):
        maps = [F.interpolate(F.avg_pool2d(f, 3, 1, 1), (GRID, GRID), mode="bilinear") for f in self.net(x)]
        feats = torch.cat([F.normalize(f, dim=1) for f in maps], dim=1)
        return F.normalize(feats.flatten(2).transpose(1, 2), dim=-1)


def handheld(im, seed, is_mask=False):
    """Random rotation, zoom, shift and brightness, identical for a photo and its mask."""
    rng = random.Random(seed)
    w, h = im.size
    angle, zoom = rng.uniform(-20, 20), rng.uniform(1.0, 1.25)
    fill = 0 if is_mask else tuple(int(v) for v in np.array(im)[:20, :20].reshape(-1, 3).mean(0))
    im = im.rotate(angle, resample=Image.NEAREST if is_mask else Image.BICUBIC, fillcolor=fill)
    cw, ch = w / zoom, h / zoom
    x, y = rng.uniform(0, w - cw), rng.uniform(0, h - ch)
    im = im.crop((int(x), int(y), int(x + cw), int(y + ch)))
    if is_mask:
        return im.resize((SIZE, SIZE), Image.NEAREST)
    gain = rng.uniform(0.8, 1.2)
    return im.point(lambda v: min(255, int(v * gain))).resize((SIZE, SIZE), Image.BICUBIC)


def photos(paths, seeds):
    """Normalized [N, 3, 448, 448] batch of simulated hand-held photos."""

    def load(p, s):
        im = handheld(Image.open(p).convert("RGB"), s)
        return (torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255 - MEAN) / STD

    with ThreadPoolExecutor(4) as pool:
        return torch.stack(list(pool.map(load, paths, seeds)))


@torch.no_grad()
def extract(model, x):
    return torch.cat([model(b.to(DEVICE)).cpu() for b in x.split(8)])


def distances(feats, bank):
    bank = bank.to(DEVICE)
    return torch.stack([(1 - (f.to(DEVICE) @ bank.T).max(dim=1).values).cpu() for f in feats])


def defect_mask(mask_path, seed):
    im = Image.open(mask_path).convert("L").point(lambda v: 255 if v > 0 else 0)
    return np.array(handheld(im, seed, is_mask=True)) > 0


def defect_patches(mask):
    """Patches touching the defect, widened by one patch. None if the crop cut the defect off."""
    if not mask.any():
        return None
    patches = mask.reshape(GRID, 14, GRID, 14).max(axis=(1, 3))
    wide = F.max_pool2d(torch.from_numpy(patches)[None, None].float(), 3, 1, 1)
    return wide[0, 0].numpy().ravel() > 0


def load_category(root):
    """Photos and masks of one VisA category: 30 reference, 60 intact and up to 60 damaged photos."""
    normal = sorted((root / "Data/Images/Normal").iterdir())
    defect = sorted((root / "Data/Images/Anomaly").iterdir())[:60]
    random.Random(0).shuffle(normal)
    support, normal = normal[:30], normal[30:90]
    test = normal + defect
    seeds = [1000 + i for i in range(len(test))]
    masks = [
        defect_mask(root / "Data/Masks/Anomaly" / f"{p.stem}.png", s) for p, s in zip(defect, seeds[len(normal) :])
    ]
    return photos(support, [5000 + i for i in range(30)]), photos(test, seeds), len(normal), masks


def score(f_support, f_test, n_normal, masks, k):
    """Photo scores [draws, photos] and hits [draws, damaged photos], NaN where the crop cut the defect off."""
    patches = [defect_patches(m) for m in masks]
    scores, hits = [], []
    for draw in range(N_DRAWS):
        d = distances(f_test, f_support[draw * 10 : draw * 10 + k].flatten(0, 1))
        scores.append(d.topk(10, dim=1).values.mean(dim=1).numpy())
        hottest = d[n_normal:].argmax(dim=1).tolist()
        hits.append([np.nan if m is None else float(m[h]) for m, h in zip(patches, hottest)])
    return np.array(scores), np.array(hits)


def evaluate(model, root, k):
    support, test, n_normal, masks = load_category(root)
    scores, hits = score(extract(model, support), extract(model, test), n_normal, masks, k)
    y = np.arange(len(test)) >= n_normal
    chance = np.mean([defect_patches(m).mean() for m in masks if m.any()])
    return {
        "auc": float(np.mean([roc_auc_score(y, s) for s in scores])),
        "hit_rate": float(np.nanmean(hits)),
        "chance": float(chance),
    }


class OnnxModel(nn.Module):
    def __init__(self, path):
        super().__init__()
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if DEVICE == "cuda" else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(path), providers=providers)
        self.in_name = self.sess.get_inputs()[0].name

    def forward(self, x):
        arr = x.detach().cpu().numpy()
        outs = [self.sess.run(None, {self.in_name: arr[i : i + 1]})[0] for i in range(len(arr))]
        return torch.from_numpy(np.concatenate(outs, axis=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", default="teacher")
    ap.add_argument("--onnx", type=Path, help="Path to exported ONNX model with image->patches interface")
    ap.add_argument("--k", type=int, default=10, choices=range(1, 11))
    ap.add_argument("--categories", nargs="+", default=TEST_CATEGORIES)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.onnx:
        model = OnnxModel(args.onnx)
        model_label = str(args.onnx)
    else:
        model = (Teacher() if args.model == "teacher" else Cnn(args.model)).eval().to(DEVICE)
        model_label = args.model
    res = {c: evaluate(model, args.data / c, args.k) for c in args.categories}
    res["mean"] = {m: float(np.mean([res[c][m] for c in args.categories])) for m in ("auc", "hit_rate", "chance")}
    for name, r in res.items():
        print(f"{name:12s} AUC {r['auc']:.3f} | hottest patch on defect {r['hit_rate']:.1%} (chance {r['chance']:.1%})")
    if args.out:
        args.out.write_text(json.dumps({"model": model_label, "k": args.k, **res}, indent=2))


if __name__ == "__main__":
    main()
