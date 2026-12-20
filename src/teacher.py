import json
from pathlib import Path
import time

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from data import CAT_COLS, NUM_COLS, ROOT, load_table

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"


class ImageDataset(Dataset):
    def __init__(self, paths: list[Path], size: int = 224):
        self.paths = paths
        self.tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        im = Image.open(self.paths[idx]).convert("RGB")
        return self.tf(im)


@torch.no_grad()
def extract_dinov2_tokens(paths):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / "dinov2_small_tokens.npz"
    if cache.exists():
        z = np.load(cache)
        return z["cls"], z["patches"], float(z["ms_per_img"])

    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, dynamic_img_size=True)
    model.eval().to(DEVICE)

    dl = DataLoader(ImageDataset(paths, size=224), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    cls_list, patch_list = [], []
    t0 = time.perf_counter()
    for xb in dl:
        xb = xb.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            feats = model.forward_features(xb)
        cls_tok = feats[:, 0, :].float().cpu().numpy()
        patch_tok = feats[:, 1:, :].float().cpu().numpy()
        cls_list.append(cls_tok)
        patch_list.append(patch_tok)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(paths)

    cls_arr = np.concatenate(cls_list, axis=0).astype(np.float32)
    patch_arr = np.concatenate(patch_list, axis=0).astype(np.float16)
    np.savez(cache, cls=cls_arr, patches=patch_arr, ms_per_img=np.array(elapsed_ms))
    print(f"Extracted DINOv2-small tokens: cls={cls_arr.shape}, patches={patch_arr.shape}, {elapsed_ms:.2f} ms/img")
    return cls_arr, patch_arr, elapsed_ms


class PatchAttentionHead(nn.Module):
    def __init__(self, dim: int = 384, hidden: int = 64):
        super().__init__()
        self.attn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.head = nn.Linear(dim, 1)

    def forward(self, patches):
        w = torch.softmax(self.attn(patches), dim=1)
        pooled = (w * patches).sum(dim=1) + 0.5 * patches.mean(dim=1)
        logits = self.head(pooled).squeeze(-1)
        return logits, pooled, w.squeeze(-1)


def fit_patch_attention(patches_tr, y_tr, patches_te, epochs=18):
    torch.manual_seed(42)
    model = PatchAttentionHead(dim=patches_tr.shape[-1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    x_tr = torch.from_numpy(patches_tr.astype(np.float32)).to(DEVICE)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(DEVICE)

    bs = 128
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x_tr), device=DEVICE)
        for i in range(0, len(x_tr), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            logits, _, _ = model(x_tr[idx])
            loss = loss_fn(logits, yt[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        tr_logits, tr_pool, _ = model(x_tr)
        x_te = torch.from_numpy(patches_te.astype(np.float32)).to(DEVICE)
        te_logits, te_pool, te_w = model(x_te)
    return (
        torch.sigmoid(te_logits).cpu().numpy(),
        tr_pool.cpu().numpy(),
        te_pool.cpu().numpy(),
        te_w.cpu().numpy(),
    )


def prep_tab_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[CAT_COLS + NUM_COLS].copy()
    for c in CAT_COLS:
        out[c] = out[c].astype(str)
    for c in NUM_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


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
    y = df["y"].to_numpy(dtype=np.int64)
    paths = df["img_path"].tolist()

    cls_tok, patch_tok, dino_ms = extract_dinov2_tokens(paths)

    gkf = GroupKFold(n_splits=5)
    folds = np.zeros(len(df), dtype=np.int64)
    for f, (_, te_idx) in enumerate(gkf.split(df, y, groups=df["sku"])):
        folds[te_idx] = f

    tab_df = prep_tab_df(df)
    oof_tab_only = np.zeros(len(df), dtype=np.float32)
    oof_cls = np.zeros(len(df), dtype=np.float32)
    oof_patch_attn = np.zeros(len(df), dtype=np.float32)
    oof_teacher_tabicl = np.zeros(len(df), dtype=np.float32)
    oof_teacher_cb = np.zeros(len(df), dtype=np.float32)
    oof_pooled_emb = np.zeros((len(df), patch_tok.shape[-1]), dtype=np.float32)

    tabicl_times = []
    for f in range(5):
        tr = folds != f
        te = folds == f
        print(f"--- Fold {f} (train={tr.sum()}, val={te.sum()}) ---")

        # 1. DINOv2 CLS linear probe
        sc = StandardScaler()
        x_cls_tr = sc.fit_transform(cls_tok[tr])
        x_cls_te = sc.transform(cls_tok[te])
        lr = LogisticRegression(C=0.1, max_iter=1000)
        lr.fit(x_cls_tr, y[tr])
        oof_cls[te] = lr.predict_proba(x_cls_te)[:, 1]

        # 2. DINOv2 Spatial Patch Attention head (plus inner-OOF logits to prevent TabICL overfitting)
        p_patch, _, te_pool, _ = fit_patch_attention(patch_tok[tr], y[tr], patch_tok[te])
        oof_patch_attn[te] = p_patch
        oof_pooled_emb[te] = te_pool

        inner_oof = np.zeros(tr.sum(), dtype=np.float32)
        tr_skus = df["sku"].iloc[tr].to_numpy()
        tr_patches = patch_tok[tr]
        tr_y = y[tr]
        inner_gkf = GroupKFold(n_splits=5)
        for itr, ite in inner_gkf.split(tr_patches, tr_y, groups=tr_skus):
            p_in, _, _, _ = fit_patch_attention(tr_patches[itr], tr_y[itr], tr_patches[ite])
            inner_oof[ite] = p_in

        eps = 1e-5
        img_logit_tr = np.log(np.clip(inner_oof, eps, 1 - eps) / (1 - np.clip(inner_oof, eps, 1 - eps)))
        img_logit_te = np.log(np.clip(p_patch, eps, 1 - eps) / (1 - np.clip(p_patch, eps, 1 - eps)))

        # 3. TabICLv2 tabular only
        clf_tab = TabICLClassifier(device=DEVICE, verbose=False)
        clf_tab.fit(tab_df.iloc[tr], y[tr])
        oof_tab_only[te] = clf_tab.predict_proba(tab_df.iloc[te])[:, 1]

        # 4. Teacher: TabICLv2 on tabular + inner-OOF patch-attention logit + unsupervised PCA(16) of patch mean
        patch_mean_tr = tr_patches.astype(np.float32).mean(axis=1)
        patch_mean_te = patch_tok[te].astype(np.float32).mean(axis=1)
        pca = PCA(n_components=16, random_state=42)
        emb_tr = pca.fit_transform(patch_mean_tr)
        emb_te = pca.transform(patch_mean_te)
        emb_cols = ["patch_attn_logit", *[f"v_{i}" for i in range(emb_tr.shape[1])]]

        img_feat_tr = np.column_stack([img_logit_tr, emb_tr])
        img_feat_te = np.column_stack([img_logit_te, emb_te])
        x_mm_tr = pd.concat([tab_df.iloc[tr].reset_index(drop=True), pd.DataFrame(img_feat_tr, columns=emb_cols)], axis=1)
        x_mm_te = pd.concat([tab_df.iloc[te].reset_index(drop=True), pd.DataFrame(img_feat_te, columns=emb_cols)], axis=1)

        t0 = time.perf_counter()
        clf_mm = TabICLClassifier(device=DEVICE, verbose=False)
        clf_mm.fit(x_mm_tr, y[tr])
        oof_teacher_tabicl[te] = clf_mm.predict_proba(x_mm_te)[:, 1]
        tabicl_times.append((time.perf_counter() - t0) * 1000.0 / te.sum())

        # 5. CatBoost sanity check on same multimodal features
        cb = CatBoostClassifier(iterations=400, depth=5, learning_rate=0.05, verbose=False, random_seed=42)
        cb.fit(x_mm_tr, y[tr], cat_features=CAT_COLS)
        oof_teacher_cb[te] = cb.predict_proba(x_mm_te)[:, 1]

    # Blend teacher logits slightly if helpful, or keep pure TabICL teacher
    eps = 1e-5
    p_clip = np.clip(oof_teacher_tabicl, eps, 1 - eps)
    teacher_logits = np.log(p_clip / (1 - p_clip)).astype(np.float32)

    metrics = {
        "n_units": int(len(df)),
        "n_skus": int(df["sku"].nunique()),
        "pos_rate": round(float(y.mean()), 4),
        "dinov2_ms_per_img_gpu": round(float(dino_ms), 2),
        "tabicl_ms_per_img_gpu": round(float(np.mean(tabicl_times)), 2),
        "models": {
            "tabicl_tab_only": eval_metrics(y, oof_tab_only),
            "dinov2_cls_only": eval_metrics(y, oof_cls),
            "dinov2_patch_attn_only": eval_metrics(y, oof_patch_attn),
            "catboost_tab_plus_patch": eval_metrics(y, oof_teacher_cb),
            "teacher_dinov2_patch_tabicl": eval_metrics(y, oof_teacher_tabicl),
        },
    }

    np.savez(
        CACHE_DIR / "teacher_oof.npz",
        interaction_id=df["interaction_id"].to_numpy(dtype=np.int64),
        folds=folds,
        y=y,
        teacher_probs=oof_teacher_tabicl,
        teacher_logits=teacher_logits,
        teacher_pooled_emb=oof_pooled_emb,
    )
    (RESULTS_DIR / "teacher_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
