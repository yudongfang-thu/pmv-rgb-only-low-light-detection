# Illumination Levels of DroneVehicle

`test_levels.csv` and `trainval_levels.csv` release the per-image illumination level of every image pair in the
official DroneVehicle dataset, per split, as used in the paper *Low-Light Vehicle Detection from RGB Images Only: A
Privileged Multi-View Learning Approach*.

| File | Rows | Key |
|---|---:|---|
| `test_levels.csv` | 8,980 | `stem` (image file name without extension) |
| `trainval_levels.csv` | 19,459 | `split` + `stem` (file names repeat across splits) |
| `prompt.txt` | — | Classification prompt and operational criteria |

## Columns

- `scene` — final illumination category used in the paper: `Day`, `Night`, `Dark night`, or `Unknown`.
- `review_a`, `review_b` — categories assigned by the two independent review passes.
- `adjudication` — `adjudicated` when the two passes disagreed and the image was re-examined at full resolution; empty
  otherwise.
- `scene_provenance` — frozen manifest provenance tag (`project_reconstruction_independent_ai_visual_review`).

## How the Levels Were Produced

The official DroneVehicle training, validation, and test splits are retained without modification. Because the dataset
does not release per-image illumination labels, the vision-language model
[GLM-5.3-Flash](https://docs.z.ai/guides/vlm/glm-5.3-flash) classified every RGB image (with the 100-pixel white borders
removed, leaving the valid `640 x 512` area) in two independent passes from ambient illumination alone into four
operational categories following the scene descriptions in the DroneVehicle paper:

- **Day** — natural daylight provides the main ambient illumination (overcast sky or shadows do not make an image Night).
- **Night** — nighttime scene with usable artificial lighting from roads, streetlights, or buildings.
- **Dark night** — nighttime scene with little or no usable artificial lighting.
- **Unknown** — ambiguous twilight, camera exposure, or insufficient visual evidence to decide.

Images on which the two passes disagreed were re-examined at full resolution before assigning the final category. No
infrared image, model output, annotation difficulty, or brightness threshold entered the labeling, and all levels were
fixed before any detector was evaluated on the test split. Note that these are project-assigned AI visual labels rather
than official DroneVehicle annotations; the total nighttime count (18,032 pairs across all three splits) differs from
the summary count in the DroneVehicle paper (13,961 pairs), which did not publish per-image illumination labels.

### Classification Prompt (`prompt.txt`)

```text
You are labeling the illumination scenario of drone images from the DroneVehicle dataset.
Look only at the valid 640 x 512 RGB image area (with the 100-pixel white borders removed) and judge solely from the ambient illumination.

Assign exactly one of the four operational categories:
- Day: natural daylight provides the main ambient illumination; overcast sky or shadows do not make an image Night.
- Night: the scene is at night and roads, streetlights or buildings provide usable artificial lighting.
- Dark night: the scene is at night and usable artificial lighting is lacking or very limited.
- Unknown: twilight, camera exposure or time of day cannot be told apart, or the image is insufficient to decide.

Rules:
1. Use only the RGB image. Do not inspect thermal infrared images, ground-truth annotations, model predictions, annotation difficulty or any pixel-brightness threshold.
2. Each image is classified in two independent passes; if the two passes disagree, re-examine the image at full resolution before assigning the final label.
3. If the image still cannot be classified reliably, assign Unknown.

Return the assigned label and a brief justification.
```

## Nighttime Subsets and Pass Agreement

Select the `Night` and `Dark night` pairs within each official split, keeping the original split membership.
Training uses 11,200 pairs. The 862 validation pairs are reserved for development. The main test population
contains 5,970 pairs. The two illumination groups and the unanimous-night subset below are drawn from that
population. Use the released CSVs to reproduce membership, since new model calls can yield different labels.

| Official split | All pairs | Night | Dark night | Nighttime subset | Day | Unknown | 4-class disagreement | Nighttime-inclusion disagreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 17,990 | 7,306 | 3,894 | 11,200 | 6,519 | 271 | 1,403 (7.80%) | 152 (0.84%) |
| Validation | 1,469 | 541 | 321 | 862 | 593 | 14 | 121 (8.24%) | 11 (0.75%) |
| Test | 8,980 | 4,901 | 1,069 | 5,970 | 2,973 | 37 | 2,039 (22.71%) | 1,411 (15.71%) |

- On the official test split, the two independent passes agreed on **6,941 of 8,980** images (**77.3%**).
- On the test nighttime subset (`5,970` images), **4,997** images were unanimously classified as nighttime (`Night` or
  `Dark night`) by both passes and the final label (`scripts/eval_test_night.py --unanimous-night-only` supports
  evaluating on this unanimous subset for sensitivity checks).
- On the test nighttime subset, mean RGB gray levels (0–255) are **55.3** for `Night` and **8.4** for `Dark night`. As a
  post-hoc descriptive check (not the labeling rule), a single gray-level threshold of `10.8` separates `Night` from
  `Dark night` on **5,563 of 5,970** test nighttime images (**93.2%**; 407 exceptions: 239 `Dark night` above 10.8 and
  168 `Night` below 10.8).
- As an additional cross-model reproducibility check, a single pass by a different model (`MiniMax-M4`) given only the
  criteria above over `480 x 384` thumbnails (without adjudication) reproduced **109 of 120** randomly sampled test
  images (**90.8%**; 7 of 11 differences were `Night` images called `Dark night`).

Use the CSV files in this directory to reproduce the paper's exact populations. The DroneVehicle images themselves are
not redistributed here.

## Checksums

```text
c23f8f1975fc02a4d17bd28f82b2df705adf938e9f47d7c94f1c783123821fab  test_levels.csv
f66e0ff81b0f68790f68b043e6cc646202993427c3e8d0961fa594e151dbeab5  trainval_levels.csv
```
