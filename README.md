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
scripts/               public DroneVehicle training and RGB test evaluation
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

The paper experiments used the following environment.

- Python 3.10
- PyTorch 2.10.0+cu128
- Ultralytics 8.4.115
- Single NVIDIA RTX 4090 (24 GiB; peak reserved memory: `5.2 GiB` RGB baseline, `12.2 GiB` PMV)

```bash
# Run all commands from the repository root.
python -m venv .venv && source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Data and Illumination Levels

- **DroneVehicle (vehicle detection, 5 classes, union ground truth):** The official training (`17,990`), validation
  (`1,469`), and test (`8,980`) splits are retained. Per-image illumination levels (`Day`, `Night`, `Dark night`,
  `Unknown`) were assigned in two independent passes by `GLM-5.3-Flash` with full-resolution re-examination of
  disagreements. The [prompt](illumination_levels/prompt.txt) describes the labeling criteria. Use the released
  [train/validation](illumination_levels/trainval_levels.csv) and [test](illumination_levels/test_levels.csv) CSVs
  to recover the exact subsets. The illumination categories are project annotations.
  - **Training nighttime subset:** `11,200` pairs (`7,306` Night + `3,894` Dark night), `211,356` union boxes.
  - **Validation nighttime subset:** `862` pairs (`541` Night + `321` Dark night), `15,480` union boxes — used **only
    for development** (no validation results are reported in the paper).
  - **Official test nighttime subset (all reported DroneVehicle results):** `5,970` pairs (`4,901` Night + `1,069` Dark
    night), `115,321` union boxes (`96,070` RGB + `19,251` infrared-added).
- **LLVIP (pedestrian detection, 1 class):** Official split (`12,025` training pairs; `3,463` test pairs with `8,302`
  annotated pedestrians), resized from `1280 x 1024` to `640 x 512`, trained separately with the same recipe.

The repository does **not** ship dataset images, detection labels, checkpoints, or internal campaign receipts. See
[`docs/data.md`](docs/data.md) and [`docs/portability.md`](docs/portability.md) for layout and contract details.

## DroneVehicle Training

Prepare cropped images and union labels as described in [docs/data.md](docs/data.md). Place the COCO-pretrained
YOLO11n checkpoint at `weights/yolo11n.pt` or pass `--weights`. Use a fresh output directory for each run.

```bash
python scripts/train_night.py --method pmv --data-root data/DroneVehicle \
  --seed 42 --device 0 --output runs/pmv_s42
python scripts/train_night.py --method rgb --data-root data/DroneVehicle \
  --seed 42 --device 0 --output runs/rgb_s42
```

Both runs use the same 11,200 training images and union labels. Only PMV reads the paired infrared images.
The loader checks the 862-image validation split separately. The script performs no checkpoint selection and
never reads the test split. It writes the selected file lists, `data.yaml` and the final epoch-200 FP32 EMA
checkpoint (`weights/last.pt`) under each output directory. Repeat with seeds `0` and `123` for the other runs.

The public script uses the released recipe and loss code. The original `release/train.py` and the configuration
schema document the internal experiment workflow and require additional files. See [portability notes](docs/portability.md).

## DroneVehicle Test Evaluation

Check the official test split and the project-assigned illumination counts with Python alone. This command
fails on incomplete or duplicate IDs, invalid categories or incorrect subset counts.

```bash
python scripts/eval_test_night.py --verify-csv-only
```

Evaluate one RGB-input checkpoint on all 5,970 nighttime images and separately on Night (4,901) and
Dark night (1,069). The evaluator reads the class names from the run's YAML and selects test images by CSV ID.
It checks the number of union boxes loaded for each of these three groups.

```bash
python scripts/eval_test_night.py \
  --checkpoint runs/pmv_s42/weights/last.pt \
  --data runs/pmv_s42/data.yaml \
  --images-dir data/DroneVehicle/test/rgb/images \
  --output runs/pmv_s42/eval_test_night
```

Add `--unanimous-night-only` to also evaluate the 4,997 images classified as nighttime in both passes and in
the final labels. `test_night_metrics.json` contains overall and per-class AP in percent, image and box counts,
and a flag (`e200_fp32_ema`) indicating whether the checkpoint records an epoch-200 FP32 EMA. Other checkpoints
can be evaluated for diagnostics. Fused-input and infrared-input controls, multi-seed summaries and paired
confidence intervals require separate evaluation or analysis.

## Main Results Summary (Official Test Splits, 3-Seed Mean)

- **DroneVehicle nighttime test subset (`5,970` images, vehicles):** RGB baseline `41.63` vs. PMV `43.09` mAP50:95
  (`+1.46` percentage points; Dark night `+2.15`, Night `+1.18`), outperforming KD (`42.15`), CWD (`41.84`), and LD
  (`40.97`) at every seed.
- **LLVIP official test split (`3,463` images, pedestrians):** RGB baseline `48.14` vs. PMV `49.37` mAP50:95 (`+1.23`
  percentage points; AP75 `47.15 -> 50.14`, AP50 `88.69 -> 88.93`).

## Citation

```bibtex
@misc{yu2027pmv,
  title     = {Low-Light Vehicle Detection from {RGB} Images Only: A Privileged Multi-View Learning Approach},
  author    = {Yu, Dongfang and Guo, Peiyao and Mao, Yongqiang and Jiang, Zhizhuo and Wu, Shiwei and Suo, Yuxi and Liu, Yu and He, You},
  year      = {2027},
  note      = {Manuscript in preparation for AFC 2027}
}
```

## License

MIT. See `LICENSE`.
