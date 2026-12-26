import json
from pathlib import Path
import shutil
import time

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from torchvision import transforms

from data import CAT_COLS, NUM_COLS, ROOT, encode_tabular, load_table
from model import EdgeStudent, OnnxStudent

RESULTS_DIR = ROOT / "results"
# Kept out of web/public, where student.onnx is the model of the defect demo
MODEL_OUT_DIR = RESULTS_DIR / "grading"
SAMPLES_DIR = MODEL_OUT_DIR / "samples"


def load_image_tensor(path: Path) -> np.ndarray:
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    im = Image.open(path).convert("RGB")
    return tf(im).unsqueeze(0).numpy().astype(np.float32)


def export_samples(df, spec: dict, session: ort.InferenceSession, n_samples: int = 8) -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    # Pick a balanced mix of Excellent and non-Excellent appliances across different product types
    chosen = []
    seen_types = set()
    for target_y in [1, 0]:
        sub = df[df["y"] == target_y]
        for _, row in sub.iterrows():
            pt = str(row["product_type"])
            if pt in seen_types and len(chosen) < n_samples - 2:
                continue
            seen_types.add(pt)
            chosen.append(row)
            if len([r for r in chosen if r["y"] == target_y]) >= n_samples // 2:
                break

    items = []
    for idx, row in enumerate(chosen):
        uid = int(row["interaction_id"])
        dst = SAMPLES_DIR / f"{uid}.jpg"
        shutil.copyfile(row["img_path"], dst)

        x_img = load_image_tensor(dst)
        x_tab = encode_tabular(df.loc[[row.name]], spec)
        prob, _ = session.run(None, {"image": x_img, "tab": x_tab})

        meta = {}
        for c in CAT_COLS:
            meta[c] = str(row[c])
        for c in NUM_COLS:
            val = row[c]
            meta[c] = None if np.isnan(val) else round(float(val), 2)

        items.append({
            "id": uid,
            "image": f"samples/{uid}.jpg",
            "grade": str(row["quality_label"]),
            "is_excellent": bool(row["y"]),
            "model_prob": round(float(prob[0, 0]), 4),
            "meta": meta,
        })

    (SAMPLES_DIR / "samples.json").write_text(json.dumps(items, indent=2))
    print(f"Exported {len(items)} sample units to {SAMPLES_DIR}")


def main() -> None:
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(RESULTS_DIR / "student_distilled.pt", map_location="cpu", weights_only=True)
    spec = json.loads((RESULTS_DIR / "tabular_spec.json").read_text())
    tab_dim = int(ckpt["tab_dim"])

    student = EdgeStudent(tab_dim=tab_dim, teacher_emb_dim=384, pretrained=False)
    student.load_state_dict(ckpt["state_dict"])
    student.eval()

    wrapper = OnnxStudent(student).eval()

    dummy_img = torch.randn(1, 3, 224, 224)
    dummy_tab = torch.randn(1, tab_dim)

    onnx_path = MODEL_OUT_DIR / "student.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_img, dummy_tab),
        str(onnx_path),
        input_names=["image", "tab"],
        output_names=["prob", "attn_map"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Ensure single self-contained ONNX file (no external .data sidecar)
    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    onnx.save_model(m, str(onnx_path), save_as_external_data=False)

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX model: {onnx_path} ({size_mb:.2f} MB)")

    # Parity check against PyTorch on real TudoBonus images
    df = load_table()
    df = df[df["has_img"]].reset_index(drop=True)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    max_prob_diff = 0.0
    max_attn_diff = 0.0
    latencies = []
    for i in range(12):
        x_img = load_image_tensor(df.loc[i, "img_path"])
        x_tab = encode_tabular(df.iloc[[i]], spec)
        with torch.no_grad():
            pt_prob, pt_attn = wrapper(torch.from_numpy(x_img), torch.from_numpy(x_tab))
        t0 = time.perf_counter()
        ort_prob, ort_attn = sess.run(None, {"image": x_img, "tab": x_tab})
        latencies.append((time.perf_counter() - t0) * 1000.0)

        max_prob_diff = max(max_prob_diff, float(np.abs(pt_prob.numpy() - ort_prob).max()))
        max_attn_diff = max(max_attn_diff, float(np.abs(pt_attn.numpy() - ort_attn).max()))

    # Warm latency (drop first 2 runs)
    cpu_ms = float(np.median(latencies[2:]))
    print(f"Parity check (12 real images): max prob diff={max_prob_diff:.2e}, max attn diff={max_attn_diff:.2e}")
    print(f"ONNX Runtime CPU median latency: {cpu_ms:.2f} ms")
    assert max_prob_diff < 1e-4 and max_attn_diff < 1e-4, "ONNX/PyTorch parity check failed!"

    # Copy tabular spec & update benchmark JSON with ONNX size + CPU latency
    shutil.copyfile(RESULTS_DIR / "tabular_spec.json", MODEL_OUT_DIR / "tabular_spec.json")
    bench = json.loads((RESULTS_DIR / "benchmark.json").read_text())
    bench["onnx_size_mb"] = round(size_mb, 2)
    bench["onnx_cpu_ms"] = round(cpu_ms, 2)
    bench["onnx_max_diff"] = float(f"{max(max_prob_diff, max_attn_diff):.2e}")
    (RESULTS_DIR / "benchmark.json").write_text(json.dumps(bench, indent=2))
    (MODEL_OUT_DIR / "benchmark.json").write_text(json.dumps(bench, indent=2))

    export_samples(df, spec, sess, n_samples=8)


if __name__ == "__main__":
    main()
