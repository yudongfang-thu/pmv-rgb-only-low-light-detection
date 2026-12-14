# Portability Notes

## Public workflow

Run the [training and evaluation examples](../README.md#dronevehicle-training) from the repository root in a
clean virtual environment. The [prepared data layout](data.md) is shared by both scripts. Neither command
needs campaign environment variables or internal run records.

- `scripts/train_night.py` trains the DroneVehicle PMV model (`MV_H`) or RGB baseline (`RGBU_H`) on one device.
  It uses the archived recipe, epoch sampler reset, paired augmentation replay for PMV, native RGB detector loss
  and final FP32 EMA exporter. PMV uses the three-view loss in `release/pvc_criterion.py`. Keep optional
  Albumentations out of this environment because its random state is outside the paired replay.
- The paper used one CUDA GPU, batch size 32, automatic mixed precision, HSV augmentation, no Mosaic and 200 epochs.
  CPU mode is useful for checking the pipeline. The public script omits the internal periodic development readout
  and resume workflow. It saves the final EMA once. The training CSV records losses and learning rates.
- `scripts/eval_test_night.py` measures AP for a single RGB checkpoint. The input YAML supplies class names.
  The CSV and `--images-dir` determine the test images. Ultralytics may report a stripped checkpoint without
  its original epoch or EMA object. Such a checkpoint cannot verify the paper endpoint.
- The scripts do not run the teacher baselines, LLVIP training, non-RGB inference controls or paired statistical
  analyses. The public workflow has been smoke-tested on synthetic data. Reproducing the reported AP requires
  the prepared datasets, corresponding initial weights and full training runs.

Run `python -m unittest discover -s tests -v` after installing the dependencies to check the released splits,
manifest selection and evaluation safeguards without downloading images or weights.

## Archived experiment workflow

`release/` contains the original training implementation and `reference/` contains its trainer and paired
loader. The `PMV_*` settings in `release/common.py` replace host-specific paths. The original command also
requires unpublished `RELEASE_FROZEN_v3.json`, `RELEASE_BINDING_v3.json` and internal run records.
`configs/night_MV_H_s42.schema.yaml` documents the seed-42 configuration, including the original
`data_contract_94.json` and `population_94.json` references. Its validation section concerns the 862-image
development subset. Editing paths alone cannot run this workflow.

`release/readout.py` is the development readout used by the archived periodic evaluation. It imports the
internal `evaluate_independent` and `diagnose_opportunities` modules. The separate comparison implementation in
`release/cmp_criterion.py` documents KD, CWD and LD. The frozen fusion teacher, experiment checkpoints,
internal GPU lease hooks and run records are excluded from this release.

## Environment Variables (`release/common.py`)

| Variable | Default | Meaning |
|---|---|---|
| `PMV_ROOT` | repository root | base for the defaults below |
| `PMV_PROJECT` | `PMV_ROOT` | project root used by the data contract |
| `PMV_CAMPAIGN` | `PMV_ROOT` | writable output root; outputs go under `$PMV_CAMPAIGN/runs` |
| `PMV_REFERENCE` | `PMV_ROOT/reference` | vendored pinned trainer |
| `PMV_PYTHON` | current interpreter | interpreter used by periodic evaluation |

## Hardware & Memory Reference

Main-table runs used a single NVIDIA RTX 4090 (24 GiB): peak reserved GPU memory averaged `5.2 GiB` for the RGB
baseline, about `5.2 GiB` for teacher-based students (KD / CWD / LD, excluding the separate teacher stage), and
`12.2 GiB` for PMV (two measured runs). Deployed inference uses the unchanged RGB YOLO11n (`2.59M` parameters,
`6.5 GFLOPs` at `640 x 640`).
