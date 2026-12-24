# multa-edge

Distilling a multimodal teacher (DINOv2 patch-attention + TabICLv2) into a 4 MB ONNX student that runs locally in the browser.

Trained on 2,160 refurbished household appliances from [TudoBonus](https://huggingface.co/datasets/TudoBonus/tudobonus) (CC BY 4.0). Target is `quality_label == "Excellent"`, evaluated with 5-fold GroupKFold by SKU so test product models are unseen during training. Only intake metadata is used; post-inspection notes are dropped.

## Held-out SKU benchmark

| Model | ROC-AUC | PR-AUC | Brier | Size |
|---|---:|---:|---:|---|
| DINOv2 CLS-only | 0.7275 | 0.4724 | 0.1769 | GPU |
| Student (labels only) | 0.7480 | 0.4921 | 0.1694 | 4.05 MB |
| DINOv2 patch-attention | 0.7598 | 0.5015 | 0.1687 | GPU |
| TabICLv2 (table only) | 0.7650 | 0.5087 | 0.1584 | GPU |
| Student distilled (ONNX) | 0.7665 | 0.5063 | 0.1588 | 4.05 MB |
| Teacher (DINOv2 + TabICLv2) | 0.7770 | 0.5204 | 0.1563 | GPU |

## Reproduce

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

For deployment (e.g. Vercel), set the root directory to `web`, build command to `npm run build`, and output directory to `dist`.
