# multa-edge

Few-shot defect highlighting in the browser. A small network distilled from DINOv2 ViT-S/14 turns each photo into 32 x 32 patch features. Every patch of a new photo is compared with the closest patch from 5 to 10 photos of intact objects, and patches without a close match are highlighted. Photos stay on the device and nothing is trained in the browser.

## Benchmark

Measured on four VisA categories (cashew, chewinggum, fryum, pipe_fryum) that were used neither for training nor for choosing the checkpoint, with 10 intact photos and simulated hand-held changes. Hit rate is the share of damaged photos where the most unusual patch lies on the damage or directly next to it.

| Model | ROC-AUC | Hit rate | Size |
|---|---:|---:|---:|
| Chance | 0.500 | 6.7% | |
| MobileNetV3-Small, not distilled | 0.862 | 70.3% | 3.7 MB |
| Distilled student (ONNX, 8-bit) | 0.932 | 85.1% | 5.8 MB |
| DINOv2 ViT-S/14 (ONNX, 8-bit) | 0.963 | 90.3% | 23.5 MB |
| DINOv2 ViT-S/14 (teacher) | 0.967 | 90.3% | 87.8 MB |

On the four validation categories (macaroni1, macaroni2, capsules, candle), the student reaches 0.744 ROC-AUC and a 45.5% hit rate. The spec is in [docs/specs/defect-demo.md](docs/specs/defect-demo.md) and all numbers are in `results/`.

## Web demo

```bash
cd web
npm install
npm run dev
npm test
```

For deployment (e.g. Vercel), set the root directory to `web`, build command to `npm run build`, and output directory to `dist`.

## Evaluate and export

Download [VisA](https://github.com/amazon-science/spot-diff) to `data/visa` first.

```bash
uv sync
uv run python src/fewshot_eval.py --data data/visa --model teacher
uv run python src/fewshot_eval.py --data data/visa --onnx web/public/model/student.onnx
uv run python src/export_patch_onnx.py --teacher --out data/teacher_int8.onnx
```

The student was trained with `src/distill_patch.py`. The script that builds its image list (`data/cache/distill_train_manifest.json`) and the arguments of the final run are not in the repository, so the training cannot be repeated exactly. The data sources are listed in `results/defect_distill_summary.json`.

## Earlier experiment: grading refurbished appliances

Predicts `quality_label == "Excellent"` for 2,160 refurbished household appliances from [TudoBonus](https://huggingface.co/datasets/TudoBonus/tudobonus) (CC BY 4.0). A teacher combining DINOv2 patch-attention and TabICLv2 is distilled into a 4 MB student. Evaluated with 5-fold GroupKFold by SKU, so test product models are unseen during training. Only intake metadata is used; post-inspection notes are dropped.

| Model | ROC-AUC | PR-AUC | Brier | Size |
|---|---:|---:|---:|---|
| DINOv2 CLS-only | 0.7275 | 0.4724 | 0.1769 | GPU |
| Student (labels only) | 0.7480 | 0.4921 | 0.1694 | 4.05 MB |
| DINOv2 patch-attention | 0.7598 | 0.5015 | 0.1687 | GPU |
| TabICLv2 (table only) | 0.7650 | 0.5087 | 0.1584 | GPU |
| Student distilled (ONNX) | 0.7665 | 0.5063 | 0.1588 | 4.05 MB |
| Teacher (DINOv2 + TabICLv2) | 0.7770 | 0.5204 | 0.1563 | GPU |

```bash
uv run python src/data.py
uv run python src/teacher.py
uv run python src/distill.py
uv run python src/export_onnx.py
```

The export is written to `results/grading/`.
