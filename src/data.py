from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "tudobonus"
IMG_DIR = DATA_DIR / "img"
HF_BASE = "https://huggingface.co/datasets/TudoBonus/tudobonus/resolve/main"
HF_API = "https://huggingface.co/api/datasets/TudoBonus/tudobonus"

GRADES = ["Excellent", "Very Good", "Good"]
CAT_COLS = ["department", "product_type", "brand", "color", "voltage"]
NUM_COLS = ["height", "width", "depth", "weight", "original_value"]


def _parse_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.replace(",", ".").str.extract(r"([\d.]+)")[0],
        errors="coerce",
    )


def download_metadata() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = DATA_DIR / "metadata.csv"
    if not meta_path.exists():
        r = requests.get(f"{HF_BASE}/metadata.csv", timeout=120)
        r.raise_for_status()
        meta_path.write_bytes(r.content)
    return meta_path


def fetch_image_list() -> dict[int, list[str]]:
    list_path = DATA_DIR / "files.txt"
    if not list_path.exists():
        r = requests.get(HF_API, timeout=60)
        r.raise_for_status()
        sibs = [
            s["rfilename"]
            for s in r.json().get("siblings", [])
            if "/" in s["rfilename"] and s["rfilename"].lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        list_path.write_text("\n".join(sorted(sibs)))
    by_unit: dict[int, list[str]] = {}
    for line in list_path.read_text().splitlines():
        if not line:
            continue
        uid_str = line.split("/", 1)[0]
        if uid_str.isdigit():
            by_unit.setdefault(int(uid_str), []).append(line)
    return by_unit


def _fetch_one(args: tuple[int, str]) -> bool:
    uid, rel = args
    out = IMG_DIR / f"{uid}.jpg"
    if out.exists():
        return True
    for _ in range(3):
        try:
            r = requests.get(f"{HF_BASE}/{rel}", timeout=30)
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            im.thumbnail((384, 384))
            out.parent.mkdir(parents=True, exist_ok=True)
            im.save(out, quality=88)
            return True
        except Exception:
            continue
    return False


def download_dataset() -> pd.DataFrame:
    meta_path = download_metadata()
    by_unit = fetch_image_list()
    df = load_table(meta_path)
    tasks = [(int(uid), by_unit[int(uid)][0]) for uid in df["interaction_id"] if int(uid) in by_unit]
    print(f"Downloading {len(tasks)} unit photos...")
    with ThreadPoolExecutor(24) as pool:
        ok = list(pool.map(_fetch_one, tasks))
    print(f"Downloaded {sum(ok)}/{len(tasks)} photos.")
    return load_table(meta_path)


def load_table(meta_path: Path | None = None) -> pd.DataFrame:
    raw = pd.read_csv(meta_path or DATA_DIR / "metadata.csv")
    df = raw.groupby("interaction_id", sort=False).first().reset_index()
    df = df[df["quality_label"].isin(GRADES)].copy()
    for col in NUM_COLS:
        df[col] = _parse_num(df[col])
    for col in CAT_COLS + ["sku"]:
        df[col] = df[col].fillna("NA").astype(str)
    df["y"] = (df["quality_label"] == "Excellent").astype(int)
    df["img_path"] = df["interaction_id"].map(lambda i: IMG_DIR / f"{int(i)}.jpg")
    df["has_img"] = df["img_path"].map(lambda p: p.exists())
    return df.reset_index(drop=True)


def fit_tabular_spec(df: pd.DataFrame, max_cats: int = 12) -> dict:
    spec = {"cat_cols": CAT_COLS, "num_cols": NUM_COLS, "categories": {}, "num_stats": {}}
    for col in CAT_COLS:
        top = df[col].value_counts().head(max_cats).index.tolist()
        spec["categories"][col] = top
    for col in NUM_COLS:
        vals = df[col].dropna().to_numpy(dtype=np.float32)
        med = float(np.median(vals)) if len(vals) else 0.0
        std = float(np.std(vals)) if len(vals) and np.std(vals) > 1e-6 else 1.0
        spec["num_stats"][col] = {
            "median": med,
            "std": std,
            "min": float(np.percentile(vals, 2)) if len(vals) else 0.0,
            "max": float(np.percentile(vals, 98)) if len(vals) else 100.0,
        }
    return spec


def encode_tabular(df: pd.DataFrame, spec: dict) -> np.ndarray:
    parts = []
    for col in spec["num_cols"]:
        st = spec["num_stats"][col]
        v = df[col].fillna(st["median"]).to_numpy(dtype=np.float32)
        v = np.clip((v - st["median"]) / st["std"], -5.0, 5.0)
        parts.append(v[:, None])
    for col in spec["cat_cols"]:
        cats = spec["categories"][col]
        vals = df[col].astype(str).to_numpy()
        onehot = np.zeros((len(df), len(cats) + 1), dtype=np.float32)
        for i, val in enumerate(vals):
            if val in cats:
                onehot[i, cats.index(val)] = 1.0
            else:
                onehot[i, -1] = 1.0
        parts.append(onehot)
    return np.concatenate(parts, axis=1).astype(np.float32)


if __name__ == "__main__":
    df = download_dataset()
    sub = df[df["has_img"]]
    print(f"Units with photos: {len(sub)} / {len(df)} | pos rate (Excellent): {sub['y'].mean():.3f} | unique SKUs: {sub['sku'].nunique()}")
