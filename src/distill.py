import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from tabicl import TabICLClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from data import ROOT, encode_tabular, fit_tabular_spec, load_table
from model import EdgeStudent
from teacher import CACHE_DIR, RESULTS_DIR, fit_patch_attention, prep_tab_df

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MultimodalDataset(Dataset):
    def __init__(
        self,
        images: list[Image.Image],
        x_tab: np.ndarray,
        y: np.ndarray,
        teacher_logits: np.ndarray | None = None,
        teacher_emb: np.ndarray | None = None,
        train: bool = False,
    ):
        self.images = images
        self.x_tab = x_tab.astype(np.float32)
        self.y = y.astype(np.float32)
        self.teacher_logits = teacher_logits.astype(np.float32) if teacher_logits is not None else None
        self.teacher_emb = teacher_emb.astype(np.float32) if teacher_emb is not None else None

        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.82, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        im = self.tf(self.images[idx])
        tab = torch.from_numpy(self.x_tab[idx])
        yt = torch.tensor(self.y[idx], dtype=torch.float32)
        t_logit = torch.tensor(self.teacher_logits[idx], dtype=torch.float32) if self.teacher_logits is not None else torch.tensor(0.0)
        t_emb = torch.from_numpy(self.teacher_emb[idx]) if self.teacher_emb is not None else torch.zeros(1)
        return im, tab, yt, t_logit, t_emb


def compute_infold_teacher_targets(df, patch_tok, y, folds):
    # inner 3-fold OOF teacher logits per training fold to avoid leakage
    cache = CACHE_DIR / "infold_teacher_logits.npy"
    if cache.exists():
        return np.load(cache)

    import pandas as pd

    tab_df = prep_tab_df(df)
    n = len(df)
    infold_logits = np.zeros((5, n), dtype=np.float32)
    eps = 1e-5

    for f in range(5):
        tr = np.where(folds != f)[0]
        tr_skus = df["sku"].iloc[tr].to_numpy()
        tr_patches = patch_tok[tr]
        tr_y = y[tr]

        # nested OOF so TabICL doesn't overfit the patch logits
        inner_probs = np.zeros(len(tr), dtype=np.float32)
        inner_gkf = GroupKFold(n_splits=3)
        for itr, ite in inner_gkf.split(tr_patches, tr_y, groups=tr_skus):
            p_val, _, _, _ = fit_patch_attention(tr_patches[itr], tr_y[itr], tr_patches[ite])

            # Nested inner OOF for itr so TabICL doesn't overfit patch logits
            sub_oof = np.zeros(len(itr), dtype=np.float32)
            sub_gkf = GroupKFold(n_splits=3)
            for str_i, ste_i in sub_gkf.split(tr_patches[itr], tr_y[itr], groups=tr_skus[itr]):
                p_sub, _, _, _ = fit_patch_attention(tr_patches[itr][str_i], tr_y[itr][str_i], tr_patches[itr][ste_i])
                sub_oof[ste_i] = p_sub

            l_tr = np.log(np.clip(sub_oof, eps, 1 - eps) / (1 - np.clip(sub_oof, eps, 1 - eps)))
            l_te = np.log(np.clip(p_val, eps, 1 - eps) / (1 - np.clip(p_val, eps, 1 - eps)))

            pca = PCA(n_components=16, random_state=42)
            e_tr = pca.fit_transform(tr_patches[itr].astype(np.float32).mean(axis=1))
            e_te = pca.transform(tr_patches[ite].astype(np.float32).mean(axis=1))
            cols = ["patch_attn_logit", *[f"v_{i}" for i in range(16)]]

            x_tr = pd.concat([tab_df.iloc[tr[itr]].reset_index(drop=True), pd.DataFrame(np.column_stack([l_tr, e_tr]), columns=cols)], axis=1)
            x_te = pd.concat([tab_df.iloc[tr[ite]].reset_index(drop=True), pd.DataFrame(np.column_stack([l_te, e_te]), columns=cols)], axis=1)

            clf = TabICLClassifier(device=DEVICE, verbose=False)
            clf.fit(x_tr, tr_y[itr])
            inner_probs[ite] = clf.predict_proba(x_te)[:, 1]

        p_clip = np.clip(inner_probs, eps, 1 - eps)
        infold_logits[f, tr] = np.log(p_clip / (1 - p_clip))
        print(f"Computed leak-free in-fold teacher logits for fold {f} (in-fold AUC={roc_auc_score(tr_y, inner_probs):.4f})")

    np.save(cache, infold_logits)
    return infold_logits


def train_student(
    tr_images: list[Image.Image],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    val_images: list[Image.Image] | None = None,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    teacher_logits_tr: np.ndarray | None = None,
    teacher_emb_tr: np.ndarray | None = None,
    distill: bool = False,
    epochs: int = 16,
    seed: int = 42,
) -> tuple[EdgeStudent, np.ndarray | None]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = EdgeStudent(tab_dim=x_tr.shape[1], teacher_emb_dim=384, pretrained=True).to(DEVICE)

    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 3e-4},
            {"params": head_params, "lr": 1.5e-3},
        ],
        weight_decay=1.5e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_ds = MultimodalDataset(tr_images, x_tr, y_tr, teacher_logits_tr, teacher_emb_tr, train=True)
    tr_dl = DataLoader(tr_ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=True, drop_last=False)

    temp = 2.0
    for _ in range(epochs):
        model.train()
        for im, tab, yt, t_logit, t_emb in tr_dl:
            im = im.to(DEVICE, non_blocking=True)
            tab = tab.to(DEVICE, non_blocking=True)
            yt = yt.to(DEVICE, non_blocking=True)

            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                logit, _, img_emb = model(im, tab)
                loss_hard = F.binary_cross_entropy_with_logits(logit, yt)
                if distill:
                    t_logit = t_logit.to(DEVICE, non_blocking=True)
                    t_emb = t_emb.to(DEVICE, non_blocking=True)
                    soft_target = torch.sigmoid(t_logit / temp)
                    loss_kd = F.binary_cross_entropy_with_logits(logit / temp, soft_target) * (temp * temp)
                    proj_emb = model.feat_proj(img_emb)
                    loss_feat = (1.0 - F.cosine_similarity(proj_emb, t_emb, dim=-1)).mean()
                    loss = 0.25 * loss_hard + 0.65 * loss_kd + 0.15 * loss_feat
                else:
                    loss = loss_hard

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    if val_images is None or x_val is None:
        return model, None

    model.eval()
    val_ds = MultimodalDataset(val_images, x_val, np.zeros(len(val_images), dtype=np.float32), train=False)
    val_dl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    preds = []
    with torch.no_grad():
        for im, tab, _, _, _ in val_dl:
            im = im.to(DEVICE, non_blocking=True)
            tab = tab.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                logit, _, _ = model(im, tab)
            preds.append(torch.sigmoid(logit).float().cpu().numpy())
    return model, np.concatenate(preds, axis=0)


def eval_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_table()
    df = df[df["has_img"]].reset_index(drop=True)

    teacher_data = np.load(CACHE_DIR / "teacher_oof.npz")
    folds = teacher_data["folds"]
    y = teacher_data["y"]
    full_teacher_logits = teacher_data["teacher_logits"]

    dino = np.load(CACHE_DIR / "dinov2_small_tokens.npz")
    patch_tok = dino["patches"]
    # Unsupervised DINOv2 patch-mean embedding (frozen pretrained -> zero leakage)
    dino_patch_mean = patch_tok.astype(np.float32).mean(axis=1)

    infold_logits = compute_infold_teacher_targets(df, patch_tok, y, folds)

    print("Preloading 2,160 unit photos into memory...")
    images = [Image.open(p).convert("RGB") for p in df["img_path"]]

    oof_raw = np.zeros(len(df), dtype=np.float32)
    oof_distilled = np.zeros(len(df), dtype=np.float32)

    t0 = time.perf_counter()
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]

        spec = fit_tabular_spec(df.iloc[tr])
        x_tr = encode_tabular(df.iloc[tr], spec)
        x_te = encode_tabular(df.iloc[te], spec)

        tr_imgs = [images[i] for i in tr]
        te_imgs = [images[i] for i in te]

        _, p_raw = train_student(
            tr_imgs, x_tr, y[tr], te_imgs, x_te, y[te],
            distill=False, epochs=16, seed=42 + f,
        )
        oof_raw[te] = p_raw

        _, p_kd = train_student(
            tr_imgs, x_tr, y[tr], te_imgs, x_te, y[te],
            teacher_logits_tr=infold_logits[f, tr],
            teacher_emb_tr=dino_patch_mean[tr],
            distill=True, epochs=16, seed=42 + f,
        )
        oof_distilled[te] = p_kd
        print(
            f"Fold {f} | student_raw AUC={roc_auc_score(y[te], p_raw):.4f} "
            f"| student_distilled AUC={roc_auc_score(y[te], p_kd):.4f}"
        )

    cv_elapsed = time.perf_counter() - t0
    m_raw = eval_metrics(y, oof_raw)
    m_kd = eval_metrics(y, oof_distilled)
    print(f"\n5-fold CV done in {cv_elapsed:.1f}s")
    print("student_raw:      ", m_raw)
    print("student_distilled:", m_kd)

    # Train final deployment student on all 2,160 units with full OOF teacher logits
    print("\nTraining final distilled student on all 2,160 units for ONNX export...")
    full_spec = fit_tabular_spec(df)
    x_all = encode_tabular(df, full_spec)
    final_model, _ = train_student(
        images, x_all, y,
        teacher_logits_tr=full_teacher_logits,
        teacher_emb_tr=dino_patch_mean,
        distill=True, epochs=16, seed=42,
    )

    n_params = sum(p.numel() for p in final_model.parameters() if p.requires_grad) - sum(
        p.numel() for p in final_model.feat_proj.parameters()
    )
    torch.save(
        {
            "state_dict": final_model.state_dict(),
            "tab_dim": x_all.shape[1],
            "n_params_inference": int(n_params),
        },
        RESULTS_DIR / "student_distilled.pt",
    )
    (RESULTS_DIR / "tabular_spec.json").write_text(json.dumps(full_spec, indent=2))

    teacher_metrics = json.loads((RESULTS_DIR / "teacher_metrics.json").read_text())
    summary = {
        **teacher_metrics,
        "student_params": int(n_params),
        "models": {
            **teacher_metrics["models"],
            "student_raw": m_raw,
            "student_distilled": m_kd,
        },
    }
    (RESULTS_DIR / "benchmark.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
