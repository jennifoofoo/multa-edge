"""ROC-AUC on the Industry Biscuit (Cookie) dataset with the ten intact photos listed in results/cookie_test.json.

    uv run python src/cookie_eval.py --data data/cookie/IndustryBiscuit --onnx web/public/model/student.onnx
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch

from fewshot_eval import MEAN, SIZE, STD, OnnxModel, distances

SELECTION = Path(__file__).resolve().parent.parent / "results/cookie_test.json"
N_ORIGINALS = 1225  # the remaining files are rotated copies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    args = ap.parse_args()
    model = OnnxModel(args.onnx)

    def features(name):
        im = Image.open(args.data / "Images" / name).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
        return model(((torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255 - MEAN) / STD)[None])[0]

    references = json.loads(SELECTION.read_text())["references"]
    bank = torch.cat([features(n) for n in references])
    with open(args.data / "Annotations.csv") as f:
        rows = [(r["file"], r["classDescription"]) for r in csv.DictReader(f)][:N_ORIGINALS]
    rows = [r for r in rows if r[0] not in references]
    scores = np.array([float(distances(features(n)[None], bank)[0].topk(10).values.mean()) for n, _ in rows])
    kinds = np.array([k for _, k in rows])
    intact = scores[kinds == "Defect_No"]
    for kind in ("all", "Defect_Shape", "Defect_Object", "Defect_Color"):
        damaged = scores[kinds != "Defect_No"] if kind == "all" else scores[kinds == kind]
        y = np.r_[np.zeros(len(intact)), np.ones(len(damaged))]
        print(f"{kind:14s} {len(damaged)} damaged, {len(intact)} intact, AUC {roc_auc_score(y, np.r_[intact, damaged]):.4f}")


if __name__ == "__main__":
    main()
