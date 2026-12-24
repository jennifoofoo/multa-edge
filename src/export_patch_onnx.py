import argparse
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from fewshot_eval import Teacher
from patch_student import EvaPatchStudent, PatchStudent


def export_and_verify(model, out_onnx: Path, quantize_int8: bool = True):
    model = model.eval().cpu()
    x = torch.randn(1, 3, 448, 448)
    with torch.no_grad():
        y_pt = model(x).numpy()

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = out_onnx.with_suffix(".fp32.tmp.onnx") if quantize_int8 else out_onnx

    torch.onnx.export(
        model,
        x,
        str(fp32_path),
        input_names=["image"],
        output_names=["patches"],
        opset_version=18,
        dynamo=False,
    )

    # Check FP32 exact parity first
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    y_fp32 = sess_fp32.run(None, {"image": x.numpy()})[0]
    fp32_max_diff = float(np.abs(y_pt - y_fp32).max())
    fp32_cos = float((y_pt * y_fp32).sum(-1).mean())
    print(f"FP32 ONNX: {fp32_path.stat().st_size / 1e6:.2f} MB | max_diff={fp32_max_diff:.2e} | cos={fp32_cos:.6f}")

    if quantize_int8:
        quantize_dynamic(str(fp32_path), str(out_onnx), weight_type=QuantType.QUInt8)
        fp32_path.unlink(missing_ok=True)
        sess_q = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        t0 = time.perf_counter()
        y_q = sess_q.run(None, {"image": x.numpy()})[0]
        ms = (time.perf_counter() - t0) * 1000
        q_cos = float((y_pt * y_q).sum(-1).mean())
        q_max_diff = float(np.abs(y_pt - y_q).max())
        # Also verify pairwise patch-distance parity (what PatchCore actually computes!)
        d_pt = 1.0 - (y_pt[0] @ y_pt[0].T)
        d_q = 1.0 - (y_q[0] @ y_q[0].T)
        d_mae = float(np.abs(d_pt - d_q).mean())
        print(
            f"INT8 ONNX: {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB) | out={y_q.shape} | "
            f"pt_vs_int8_cos={q_cos:.5f} | dist_mae={d_mae:.4f} | cpu_ms={ms:.0f}"
        )
    else:
        print(f"Saved FP32 ONNX: {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, help="Student checkpoint .pt (omit with --teacher)")
    ap.add_argument("--teacher", action="store_true", help="Export 8-bit quantized DINOv2 Teacher (Plan B)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fp32", action="store_true", help="Export FP32 instead of INT8")
    args = ap.parse_args()

    if args.teacher:
        import timm
        import torch.nn as nn
        import torch.nn.functional as F

        class StaticTeacher(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=448)

            def forward(self, x):
                return F.normalize(self.net.forward_features(x)[:, 1:], dim=-1)

        export_and_verify(StaticTeacher(), args.out, quantize_int8=not args.fp32)
        return

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if ckpt["backbone"] == "eva02_tiny":
        model = EvaPatchStudent(out_dim=ckpt["out_dim"], n_blocks=ckpt["n_blocks"], pretrained=False)
    else:
        model = PatchStudent(
            backbone=ckpt["backbone"],
            out_dim=ckpt["out_dim"],
            mid_dim=ckpt["mid_dim"],
            n_blocks=ckpt["n_blocks"],
            pretrained=False,
        )
    model.load_state_dict(ckpt["state_dict"])
    export_and_verify(model, args.out, quantize_int8=not args.fp32)


if __name__ == "__main__":
    main()
