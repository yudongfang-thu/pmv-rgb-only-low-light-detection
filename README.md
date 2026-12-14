# Low-Light Vehicle Detection from RGB Images Only: A Privileged Multi-View Learning Approach

Official code and illumination-level release for:

> **Low-Light Vehicle Detection from RGB Images Only: A Privileged Multi-View Learning Approach**  
> Dongfang Yu, Peiyao Guo, Yongqiang Mao, Zhizhuo Jiang, Shiwei Wu, Yuxi Suo\*, Yu Liu, You He  
> *Target venue: AFC 2027 (Springer LNCS proceedings).*

Registered RGB--thermal-infrared pairs are used **only during training** to form privileged views over one shared-weight
detector (`YOLO11n`). At inference, the deployed model processes a single-modality RGB image alone with unchanged
architecture and inference cost (`2.59M` parameters, `6.5 GFLOPs` at `640 x 640`).

## Method Overview

For every registered RGB--infrared training pair, a single shared-weight detector is supervised on three spatially
aligned views with the same detection labels:

| View | Definition | Role during training |
|---|---|---|
| Clean RGB | `x` | deployment view (sole input at inference; batch-norm running stats updated here only) |
| Fusion | `(x + x_ir) / 2` | brings thermal contours and structure into shared weights |
| Illumination-perturbed | `(x + J(x)) / 2`, photometric jitter `J` | encourages stability under brightness, contrast and noise variations; reduces dark-night FPs at a fixed threshold |

Each view receives the native YOLO11n detection loss (`lambda_c = 1.0`, `lambda_f = lambda_j = 0.5`). Stop-gradient
class probabilities on the two auxiliary views supervise clean-view class probabilities via dense Bernoulli-KL
self-distillation (`lambda_kd = 0.5`, normalized by total detection weight `2.0`). Before each auxiliary forward pass,
batch-normalization running mean, running variance, and batch counter are saved and restored afterward so inference
statistics reflect the clean RGB distribution only.

## Repository Layout

```text
release/               frozen training release (release_xm_hsv2_r1 + cmp94_r2 cmp_criterion.py)
reference/             vendored trainer/loader required by release/
scripts/               standalone official test-night evaluation script (eval_test_night.py)
configs/               main training configuration schema (HSV on, Mosaic off)
docs/                  data contract, splits and portability notes
illumination_levels/   per-image DroneVehicle illumination levels (all splits) and GLM-5.3-Flash prompt
```

- `release/pvc_criterion.py` implements the three views, dense Bernoulli-KL self-distillation, and BN statistics
  isolation.
- `release/cmp_criterion.py` matches `release_xm_hsv2_cmp94_r2` (the exact comparison-arm implementation for KD, CWD, and
  LD with the frozen fusion teacher).
- `release/common.py` adapts private host paths to `PMV_*` environment variables while keeping the optimization code
  unchanged.

## Environment

Pinned environment used for the paper's experiments:

- Python 3.10
- PyTorch 2.10.0+cu128
- Ultralytics 8.4.115
- Single NVIDIA RTX 4090 (24 GiB; peak reserved memory: `5.2 GiB` RGB baseline, `12.2 GiB` PMV)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data and Illumination Levels

- **DroneVehicle (vehicle detection, 5 classes, union ground truth):** The official training (`17,990`), validation
  (`1,469`), and test (`8,980`) splits are retained. Per-image illumination levels (`Day`, `Night`, `Dark night`,
  `Unknown`) were assigned in two independent passes by `GLM-5.3-Flash` with full-resolution re-examination of
  disagreements; the exact classification prompt (`illumination_levels/prompt.txt`) and per-image CSVs for all splits
  (`trainval_levels.csv`, `test_levels.csv`) are included in `illumination_levels/`.
  - **Training nighttime subset:** `11,200` pairs (`7,306` Night + `3,894` Dark night), `211,356` union boxes.
  - **Validation nighttime subset:** `862` pairs (`541` Night + `321` Dark night), `15,480` union boxes — used **only
    for development** (no validation results are reported in the paper).
  - **Official test nighttime subset (all reported DroneVehicle results):** `5,970` pairs (`4,901` Night + `1,069` Dark
    night), `115,321` union boxes (`96,070` RGB + `19,251` infrared-added).
- **LLVIP (pedestrian detection, 1 class):** Official split (`12,025` training pairs; `3,463` test pairs with `8,302`
  annotated pedestrians), resized from `1280 x 1024` to `640 x 512`, trained separately with the same recipe.

The repository does **not** ship dataset images, detection labels, checkpoints, or internal campaign receipts. See
[`docs/data.md`](docs/data.md) and [`docs/portability.md`](docs/portability.md) for layout and contract details.

## Training

```bash
export PMV_CAMPAIGN="$(pwd)"          # outputs go under $PMV_CAMPAIGN/runs
cd release
python train.py --config ../configs/night_MV_H_s42.schema.yaml \
                --output "$PMV_CAMPAIGN/runs/night_MV_H_s42" --mode train
```

`configs/night_MV_H_s42.schema.yaml` is the configuration **schema** (main recipe: HSV on, Mosaic off, 200 epochs, fixed
final-epoch FP32 EMA without checkpoint selection); local dataset paths and SHA256 digests must be populated for your
copy of DroneVehicle.

## Evaluation on the Official Test Nighttime Subset

All DroneVehicle metrics reported in the paper use the fixed last-epoch (E200) FP32 EMA checkpoint evaluated on the RGB
view of the `5,970`-image official test nighttime subset (`Night` + `Dark night`). Use the standalone evaluator:

```bash
# 1. Verify illumination_levels/test_levels.csv counts (no dataset required)
python scripts/eval_test_night.py --verify-csv-only

# 2. Evaluate a trained checkpoint on all 5,970 nighttime test images, plus Night (4,901) and Dark night (1,069)
python scripts/eval_test_night.py \
  --checkpoint runs/night_MV_H_s42/weights/last.pt \
  --data data/night_union/rgb_union.data.yaml \
  --images-dir /path/to/dronevehicle/test/rgb/images \
  --output runs/night_MV_H_s42/eval_test_night
```

Pass `--unanimous-night-only` to also report metrics on the `4,997` test images unanimously classified as nighttime by
both review passes and the final label. Note that `release/readout.py` is the archived frozen dev-validation readout
script from `release_xm_hsv2_r1` (binding the `862`-image validation split and internal campaign harness modules); see
[`docs/portability.md`](docs/portability.md).

## Main Results Summary (Official Test Splits, 3-Seed Mean)

- **DroneVehicle nighttime test subset (`5,970` images, vehicles):** RGB baseline `41.63` vs. PMV `43.09` mAP50:95
  (`+1.46` percentage points; Dark night `+2.15`, Night `+1.18`), outperforming KD (`42.15`), CWD (`41.84`), and LD
  (`40.97`) at every seed.
- **LLVIP official test split (`3,463` images, pedestrians):** RGB baseline `48.14` vs. PMV `49.37` mAP50:95 (`+1.23`
  percentage points; AP75 `47.15 -> 50.14`, AP50 `88.69 -> 88.93`).

## Citation

```bibtex
@inproceedings{yu2027pmv,
  title     = {Low-Light Vehicle Detection from {RGB} Images Only: A Privileged Multi-View Learning Approach},
  author    = {Yu, Dongfang and Guo, Peiyao and Mao, Yongqiang and Jiang, Zhizhuo and Wu, Shiwei and Suo, Yuxi and Liu, Yu and He, You},
  booktitle = {Aerospace Frontiers Conference (AFC)},
  year      = {2027},
  note      = {Manuscript}
}
```

## License

MIT. See `LICENSE`.
