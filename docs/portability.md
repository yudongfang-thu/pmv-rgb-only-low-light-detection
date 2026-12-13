# Portability Notes

This repository contains the frozen research release used for the manuscript together with standalone evaluation and
illumination-label artifacts:

1. `release/` is the frozen training release from the campaign (`release_xm_hsv2_r1`, plus
   `release_xm_hsv2_cmp94_r2/cmp_criterion.py` for the KD / CWD / LD teacher-distillation baselines). Only
   `release/common.py` was adapted to replace private host paths with `PMV_*` environment variables; the training and
   loss code is unchanged.
2. `reference/` is the vendored trainer/loader required by `release/` so the full optimization path can be inspected end
   to end.
3. `scripts/eval_test_night.py` is a self-contained evaluation script for the official DroneVehicle test nighttime
   subset (`5,970` images, plus `Night` / `Dark night` and unanimous-night stratification via
   `illumination_levels/test_levels.csv`) using standard Ultralytics without internal host dependencies.

## Environment Variables (`release/common.py`)

| Variable | Default | Meaning |
|---|---|---|
| `PMV_ROOT` | repository root | base for the defaults below |
| `PMV_PROJECT` | `PMV_ROOT` | project root used by the data contract |
| `PMV_CAMPAIGN` | `PMV_ROOT` | writable output root; outputs go under `$PMV_CAMPAIGN/runs` |
| `PMV_REFERENCE` | `PMV_ROOT/reference` | vendored pinned trainer |
| `PMV_PYTHON` | current interpreter | interpreter used by periodic evaluation |

## Note on `release/readout.py` vs. `scripts/eval_test_night.py`

- **`scripts/eval_test_night.py`** (recommended public entry point): evaluates any trained RGB YOLO11n EMA checkpoint on
  the official `5,970`-image DroneVehicle test nighttime subset (and `Night` / `Dark night` splits) using standard
  Ultralytics and `illumination_levels/test_levels.csv`, with no missing external modules.
- **`release/readout.py`** (archived frozen dev-validation readout): retained verbatim from `release_xm_hsv2_r1` for
  provenance. It evaluates the `862`-image development validation split and imports two internal host harness modules
  (`evaluate_independent`, `diagnose_opportunities`) that are not bundled in this repository.

## What Is Not Shipped

- Dataset images, detection labels, trained checkpoints, and internal host data-contract receipts.
- Internal GPU lease and run-receipt hooks: `reference/legacy_oev1/train_object_evidence.py` replaces them with no-op
  stubs (`require_bound_lease_from_environment` returns one GPU; receipts are skipped) without affecting optimization.
- Exact host campaign configs: `configs/night_MV_H_s42.schema.yaml` preserves the exact main training recipe (HSV on,
  Mosaic off) and full schema, with local paths and SHA256 digests replaced by placeholders.
- Frozen host-94 teacher checkpoint (`night_FUSIONNU_s42_r3`) referenced by `release/cmp_criterion.py` for KD / CWD / LD
  baselines (its SHA256 digest `05736335...` and verification logic from `cmp94_r2` are preserved verbatim for
  provenance).

## Hardware & Memory Reference

Main-table runs used a single NVIDIA RTX 4090 (24 GiB): peak reserved GPU memory averaged `5.2 GiB` for the RGB
baseline, about `5.2 GiB` for teacher-based students (KD / CWD / LD, excluding the separate teacher stage), and
`12.2 GiB` for PMV (two measured runs). Deployed inference uses the unchanged RGB YOLO11n (`2.59M` parameters,
`6.5 GFLOPs` at `640 x 640`).
