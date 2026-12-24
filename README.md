# multa-edge

A 4 MB model that looks at one photo and a few specs of a refurbished appliance and estimates how likely it is to be graded "Excellent". It runs in the browser, so photos stay on your device. You can try it at [multa-edge.jennifer-nikolovic.com](https://multa-edge.jennifer-nikolovic.com).

The small model (MobileNetV3) was trained on the predictions of a larger teacher model, which uses DINOv2 for the photo and TabICLv2 for the specs.

The data is 2,160 household appliances from [TudoBonus](https://huggingface.co/datasets/TudoBonus/tudobonus) (CC BY 4.0), and about 26% of them are graded "Excellent". The inspectors' notes about defects are left out because they would give the grade away.

## Results

All scores come from 5-fold cross-validation, split so that the product models (SKUs) in the test fold never appear in training. The small model (student) performs about as well as TabICLv2 on the specs alone.

| Model | ROC-AUC | PR-AUC | Brier | Size |
|---|---:|---:|---:|---|
| DINOv2 CLS-only | 0.7275 | 0.4724 | 0.1769 | GPU |
| Student (labels only) | 0.7480 | 0.4921 | 0.1694 | 4.05 MB |
| DINOv2 patch-attention | 0.7598 | 0.5015 | 0.1687 | GPU |
| TabICLv2 (table only) | 0.7650 | 0.5087 | 0.1584 | GPU |
| Student distilled (ONNX) | 0.7665 | 0.5063 | 0.1588 | 4.05 MB |
| Teacher (DINOv2 + TabICLv2) | 0.7770 | 0.5204 | 0.1563 | GPU |

## Use of a single photo

The model only uses the first photo of each appliance. In the other photos, scratches and dents are often marked with small arrow stickers from the inspection, which give away part of the grade. With all photos, the teacher reaches 0.840 instead of 0.777 ROC-AUC, but the presence of a sticker alone already reaches 0.81. In the first photos, a sticker was detected for only 6 of 2,160 appliances.

## Run the training

```bash
uv sync
uv run python src/data.py
uv run python src/teacher.py
uv run python src/distill.py
uv run python src/export_onnx.py
```

## Web demo

```bash
cd web
npm install
npm run dev
```

To deploy on Vercel, set the root directory to `web`, the build command to `npm run build` and the output directory to `dist`.
