# multa-edge

Few-shot defect highlighting in the browser. A small network turns each photo into 32 x 32 patch features. Every patch of a new photo is compared with the closest patch from 5 to 10 photos of intact objects, and patches without a close match are highlighted. Photos stay on the device and nothing is trained in the browser.

The method is the one from [PatchCore](https://arxiv.org/abs/2106.08265) and [AnomalyDINO](https://arxiv.org/abs/2405.14529). This repository makes it small enough to run in a phone browser.

## Benchmark

Four VisA categories (cashew, chewinggum, fryum, pipe_fryum) that were used neither for training nor for choosing the checkpoint, with 10 intact photos and simulated hand-held changes. Hit rate is the share of damaged photos where the most unusual patch lies on the damage or directly next to it. Brackets are 95% bootstrap intervals over photos. The setup differs from the usual VisA protocol, so the numbers cannot be compared with published ones.

| Model | ROC-AUC | Hit rate | Size |
|---|---:|---:|---:|
| Chance | 0.500 | 6.7% | |
| MobileNetV3-Small | 0.862 [0.829, 0.891] | 70.3% [65.0, 75.4] | 3.7 MB |
| EVA-02 Tiny, first 3 blocks (8-bit) | 0.904 [0.878, 0.927] | 83.9% [79.7, 87.8] | 2.9 MB |
| EVA-02 Tiny, first 6 blocks (8-bit) | 0.935 [0.915, 0.954] | 87.5% [84.0, 91.1] | 4.3 MB |
| EVA-02 Tiny, first 9 blocks (8-bit) | 0.911 [0.885, 0.935] | 82.5% [78.1, 86.4] | 5.8 MB |
| Distilled student, used in the demo (8-bit) | 0.931 [0.910, 0.952] | 85.4% [81.3, 89.2] | 5.8 MB |
| DINOv2 ViT-S/14, teacher | 0.967 [0.953, 0.979] | 90.3% [87.1, 93.3] | 87.8 MB |

### Distillation brought no measurable gain

The student is EVA-02 Tiny with 9 blocks, trained to reproduce DINOv2 features. Compared with the same 9 blocks without that training, the difference on the test categories is within the uncertainty (ROC-AUC +0.020 [-0.001, 0.042]). On the validation categories (macaroni1, macaroni2, capsules, candle), the student finds 8.2 percentage points fewer defects [3.3, 13.5]. This is a single training run.

The validation categories are harder for every model. DINOv2 reaches 0.814 ROC-AUC and a 69.0% hit rate there, the student 0.744 and 47.2%.

### Model size

![Hit rate by model size for small, medium and large defects](results/size_sweep.png)

Hit rate on all eight categories, with defects split into thirds by area within each category. When DINOv2 is cut from 12 to 2 blocks, the hit rate falls from 76% to 31% for small defects and from 82% to 54% for large ones. Size alone does not decide the result: the first 3 blocks of EVA-02 Tiny (2.9 MB) reach about the hit rate of 8 DINOv2 blocks (16.3 MB), with a lower ROC-AUC. The curves are measured in full precision, the student in 8 bit.

### Cookies

On the [Industry Biscuit (Cookie)](https://www.kaggle.com/datasets/imonbilk/industry-biscuit-cookie-dataset) dataset, the circle was on the damage in 4 of 5 randomly drawn photos. ROC-AUC over 1,215 photos is 0.961, and 0.962 for EVA-02 Tiny with 9 blocks. These are cropped industrial photos. A test with own phone photos is still open.

All numbers are in `results/`, the spec is in [docs/specs/defect-demo.md](docs/specs/defect-demo.md). Results of the 8-bit models vary slightly between machines.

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
uv run pytest
uv run python src/fewshot_eval.py --data data/visa --model teacher
uv run python src/fewshot_eval.py --data data/visa --onnx web/public/model/student.onnx
uv run python src/size_sweep.py --data data/visa
uv run python src/plot_size_sweep.py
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
