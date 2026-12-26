# Defect demo

## Goal

Someone takes 5 to 10 phone photos of intact objects of the same kind, then one of a damaged object, and the page highlights the damage. Everything runs in the browser and no photo leaves the device. This replaces the appliance grading demo.

## How it works

1. A small network turns each photo into 32 x 32 patch features.
2. The features of the intact photos are kept in memory.
3. Each patch of the new photo is compared with the closest stored patch. Patches without a close match are highlighted.

The small network is distilled from DINOv2 ViT-S/14. The user's photos are only compared, nothing is trained in the browser.

## Baseline

VisA snack categories (cashew, chewinggum, fryum, pipe_fryum), 10 intact photos, simulated hand-held changes, mean of 3 photo sets, measured with `src/fewshot_eval.py`.

| Model | ROC-AUC | Hottest patch on defect |
|---|---:|---:|
| DINOv2 ViT-S/14 (teacher) | 0.967 | 90.3% |
| MobileNetV3-Small, not distilled | 0.862 | 70.3% |
| Chance | 0.500 | 6.7% |

## Acceptance criteria

Model
- At least 0.93 mean ROC-AUC and 85% hit rate with the setup above.
- ONNX file of at most 6 MB.
- The four snack categories are used for the final measurement only, never for training or for choosing a checkpoint.
- If the target is missed, the page uses the quantized teacher instead.

Page
- Works on an iPhone in Safari with own photos from the camera or the library.
- Has ready-made examples, so it can be tried without taking photos.
- Shows the highlighted region. It gives no "damaged: yes or no" verdict, because a threshold from 10 photos was unreliable in the first test.
- States what it cannot do: objects have to look alike, the background should be plain, and small or low-contrast damage can be missed.

Go live
- Tested with real phone photos of 10 intact and 5 damaged cookies. The highlight has to be on the damage in at least 4 of 5.
- Status 2026-12-26: 4 of 5 with photos from the Industry Biscuit (Cookie) dataset (`results/cookie_test.json`). These are cropped industrial photos. The test with own phone photos, including HEIC, is still open.

## Model interface

- Input `image`: float32 `[1, 3, 448, 448]`, RGB, ImageNet mean and std
- Output `patches`: float32 `[1, 1024, D]`, row by row, L2-normalized, D at most 384

## Test cases

- Browser and Python highlight the same patch for the bundled example photos, and patch distances differ by less than 0.1. The 8-bit model already varies by about 0.02 between ONNX Runtime settings.
- An intact photo that is also in memory gives distances close to 0.
- Fewer than 5 intact photos shows a hint and no result.
- Removing an intact photo updates the result.
- Portrait, landscape and HEIC photos from the iPhone library load correctly.

## Out of scope

Grades, appliance specs, accounts, storing photos, and detecting the type of damage.

## Data

VisA (CC BY 4.0), https://github.com/amazon-science/spot-diff
