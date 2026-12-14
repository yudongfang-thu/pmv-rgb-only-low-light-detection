"""Standalone evaluation script for the official DroneVehicle test nighttime subset.

Evaluates a trained RGB YOLO11n FP32-EMA checkpoint (e.g. ``weights/last.pt``) on:
  - all 5,970 nighttime test pairs (Night + Dark night),
  - the 4,901 Night test pairs, and
  - the 1,069 Dark night test pairs,
using ``illumination_levels/test_levels.csv`` and Ultralytics ``DetectionValidator`` (imgsz=640).

Optionally pass ``--unanimous-night-only`` to evaluate on the 4,997 test pairs classified as
nighttime (Night or Dark night) in both independent passes and in the final label.

Each run reports metrics for one checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

NIGHT_SCENES = ("Night", "Dark night")
TEST_SCENE_COUNTS = {"Day": 2973, "Night": 4901, "Dark night": 1069, "Unknown": 37}
UNION_BOXES = {"nighttime_all": 115321, "night": 87713, "dark_night": 27608}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def load_test_levels(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"stem", "scene", "review_a", "review_b"}
    if not rows or not required.issubset(rows[0].keys()):
        raise ValueError(f"Invalid levels CSV schema in {csv_path}")
    expected = sum(TEST_SCENE_COUNTS.values())
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} test rows, found {len(rows)}.")
    if {r["stem"] for r in rows} != {f"{i:05d}" for i in range(1, expected + 1)}:
        raise ValueError("Expected each test stem from 00001 to 08980 exactly once.")
    for row in rows:
        for column in ("scene", "review_a", "review_b"):
            if row[column] not in TEST_SCENE_COUNTS:
                raise ValueError(f"Invalid {column} label for {row['stem']}: {row[column]!r}")
    counts = Counter(r["scene"] for r in rows)
    if counts != TEST_SCENE_COUNTS:
        raise ValueError(f"Expected test scene counts {TEST_SCENE_COUNTS}, found {dict(counts)}.")
    return rows


def partition_stems(rows: list[dict[str, str]]) -> dict[str, list[str]]:
    night = sorted(r["stem"] for r in rows if r["scene"] == "Night")
    dark = sorted(r["stem"] for r in rows if r["scene"] == "Dark night")
    all_night = sorted(r["stem"] for r in rows if r["scene"] in NIGHT_SCENES)
    unanimous = sorted(
        r["stem"]
        for r in rows
        if r["scene"] in NIGHT_SCENES
        and r["review_a"] in NIGHT_SCENES
        and r["review_b"] in NIGHT_SCENES
    )
    return {
        "nighttime_all": all_night,
        "night": night,
        "dark_night": dark,
        "unanimous_night": unanimous,
    }


def resolve_images(images_dir: Path, stems: list[str]) -> list[str]:
    by_stem: dict[str, Path] = {}
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            if p.stem in by_stem:
                raise ValueError(f"Duplicate image stem {p.stem} in {images_dir}.")
            # Ultralytics locates labels relative to the image path. Keep links in the union tree.
            by_stem[p.stem] = p.absolute()
    missing = [s for s in stems if s not in by_stem]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} images in {images_dir}, e.g. {missing[:5]}"
        )
    return [str(by_stem[s]) for s in stems]


def run_subset_val(model, base_cfg: dict, image_paths: list[str], args, workdir: Path, tag: str) -> dict:
    import yaml

    split_txt = workdir / f"{tag}.txt"
    split_txt.write_text("\n".join(image_paths) + "\n", encoding="utf-8")

    data_cfg = {
        "path": str(workdir),
        "train": str(split_txt),
        "val": str(split_txt),
        "test": str(split_txt),
        "names": base_cfg["names"],
    }
    if "nc" in base_cfg:
        data_cfg["nc"] = base_cfg["nc"]
    data_yaml = workdir / f"{tag}.yaml"
    data_yaml.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        plots=False,
        save_json=False,
        verbose=False,
        project=str(args.output.absolute() / "ultralytics"),
        name=tag,
        exist_ok=True,
    )
    gt = int(sum(metrics.nt_per_class))
    if tag in UNION_BOXES and gt != UNION_BOXES[tag]:
        raise ValueError(
            f"{tag}: expected {UNION_BOXES[tag]} union boxes, loaded {gt}. "
            "Check that the labels paired with --images-dir are the RGB + infrared union labels."
        )
    per_class = []
    for idx, class_id in enumerate(metrics.box.ap_class_index):
        cid = int(class_id)
        per_class.append(
            {
                "class_id": cid,
                "name": model.names[cid],
                "AP50": round(float(metrics.box.all_ap[idx, 0]) * 100.0, 4),
                "AP75": round(float(metrics.box.all_ap[idx, 5]) * 100.0, 4),
                "mAP50_95": round(float(metrics.box.all_ap[idx].mean()) * 100.0, 4),
            }
        )
    return {
        "images": len(image_paths),
        "gt_boxes": gt,
        "mAP50_95": round(float(metrics.box.map) * 100.0, 4),
        "AP50": round(float(metrics.box.map50) * 100.0, 4),
        "AP75": round(float(metrics.box.map75) * 100.0, 4),
        "per_class": per_class,
    }


def main() -> None:
    default_levels = Path(__file__).resolve().parents[1] / "illumination_levels" / "test_levels.csv"
    parser = argparse.ArgumentParser(
        description="Evaluate an RGB YOLO11n checkpoint on the official DroneVehicle test nighttime subset."
    )
    parser.add_argument("--checkpoint", type=Path, help="Path to trained EMA checkpoint (e.g. weights/last.pt).")
    parser.add_argument("--data", type=Path, help="YOLO YAML for class names and optional nc. Split paths are ignored.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        help="Test RGB images with union labels (e.g. test/rgb/images/ and test/rgb/labels/).",
    )
    parser.add_argument("--levels", type=Path, default=default_levels, help="Path to illumination_levels/test_levels.csv.")
    parser.add_argument("--output", type=Path, default=Path("eval_test_night_out"), help="Output directory for JSON metrics.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size (paper: 640).")
    parser.add_argument("--batch", type=int, default=32, help="Validation batch size (paper: 32).")
    parser.add_argument("--workers", type=int, default=4, help="Data loader worker count.")
    parser.add_argument("--device", default="0", help="CUDA device id or 'cpu'.")
    parser.add_argument(
        "--unanimous-night-only",
        action="store_true",
        help="Also evaluate on the 4,997 test images unanimously labeled Night or Dark night in both passes and final label.",
    )
    parser.add_argument(
        "--verify-csv-only",
        action="store_true",
        help="Verify illumination_levels/test_levels.csv counts without running Ultralytics inference.",
    )
    args = parser.parse_args()

    try:
        rows = load_test_levels(args.levels)
    except ValueError as exc:
        parser.error(str(exc))
    parts = partition_stems(rows)
    if len(parts["unanimous_night"]) != 4997:
        parser.error(f"Expected 4997 unanimous nighttime pairs, found {len(parts['unanimous_night'])}.")
    summary = {
        "levels_csv": str(args.levels),
        "total_test_rows": len(rows),
        "counts": {k: len(v) for k, v in parts.items()},
    }
    if args.verify_csv_only:
        print(json.dumps(summary, indent=2))
        return

    if not args.checkpoint or not args.data or not args.images_dir:
        parser.error("--checkpoint, --data, and --images-dir are required unless --verify-csv-only is set.")

    import torch
    import yaml
    from ultralytics import YOLO

    base_cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    if "names" not in base_cfg:
        raise ValueError(f"Dataset YAML {args.data} must define 'names'.")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", -1)  # Ultralytics stores zero-based epochs and uses -1 for stripped checkpoints.
    epoch = epoch + 1 if isinstance(epoch, int) and epoch >= 0 else None
    ema = ckpt.get("ema")
    ema_fp32 = bool(
        ema is not None
        and all(t.dtype == torch.float32 for t in ema.state_dict().values() if torch.is_tensor(t) and t.is_floating_point())
    )

    model = YOLO(str(args.checkpoint), task="detect")
    args.output.mkdir(parents=True, exist_ok=True)

    targets = ["nighttime_all", "night", "dark_night"]
    if args.unanimous_night_only:
        targets.append("unanimous_night")

    results = {
        "checkpoint": str(args.checkpoint.resolve()),
        "epoch": epoch,
        "ema_fp32_verified": ema_fp32,
        "e200_fp32_ema": epoch == 200 and ema_fp32,
        "imgsz": args.imgsz,
        "levels_csv": str(args.levels.resolve()),
        "subsets": {},
    }
    with tempfile.TemporaryDirectory(prefix="pmv_test_night_") as tmp:
        workdir = Path(tmp)
        for tag in targets:
            paths = resolve_images(args.images_dir, parts[tag])
            results["subsets"][tag] = run_subset_val(model, base_cfg, paths, args, workdir, tag)

    out_json = args.output / "test_night_metrics.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
