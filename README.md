# multa-edge

A 4 MB model that looks at one photo and a few specs of a refurbished appliance and estimates how likely it is to be graded "Excellent". It runs in the browser, so photos stay on your device. You can try it at [multa-edge.jennifer-nikolovic.com](https://multa-edge.jennifer-nikolovic.com).

I first trained a bigger model that uses DINOv2 for the photo and TabICLv2 for the specs, and then trained the small one (MobileNetV3) on its predictions.

The data is 2,160 household appliances from [TudoBonus](https://huggingface.co/datasets/TudoBonus/tudobonus) (CC BY 4.0), and about 26% of them are graded "Excellent". The inspectors' notes about defects are left out because they would give the grade away.

## Results

All scores come from 5-fold cross-validation, split so that the product models (SKUs) in the test fold never appear in training. The small model ends up about as good as TabICLv2 on the specs alone, so the photo adds less than I expected.

| Model | ROC-AUC | PR-AUC | Brier | Size |
|---|---:|---:|---:|---|
| DINOv2 CLS-only | 0.7275 | 0.4724 | 0.1769 | GPU |
| Student (labels only) | 0.7480 | 0.4921 | 0.1694 | 4.05 MB |
| DINOv2 patch-attention | 0.7598 | 0.5015 | 0.1687 | GPU |
| TabICLv2 (table only) | 0.7650 | 0.5087 | 0.1584 | GPU |
| Student distilled (ONNX) | 0.7665 | 0.5063 | 0.1588 | 4.05 MB |
| Teacher (DINOv2 + TabICLv2) | 0.7770 | 0.5204 | 0.1563 | GPU |

## Why only one photo

With all photos of an appliance the big model goes from 0.777 to 0.840 ROC-AUC, but part of that comes from small arrow stickers that inspectors put next to scratches and dents. Checking whether there is a sticker already gets 0.81 without looking at anything else. The first photo almost never has one (6 of 2,160), so I only use that.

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
