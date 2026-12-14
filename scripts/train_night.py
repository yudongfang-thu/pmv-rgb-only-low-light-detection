"""Train PMV or its RGB baseline on the released DroneVehicle nighttime split."""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import yaml
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.models.yolo.detect import DetectionTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "release"), str(ROOT / "reference" / "legacy_oev1")]
from checkpoint import restart_epoch_loader
from eval_test_night import NIGHT_SCENES, resolve_images
from native_recipe import RECIPE
from paired_full_aug import allow_full_augmentation
from paired_rgbir_data import DualLabelRGBIRDataset
from pvc_criterion import make_type
from train import export_last

NAMES = ["car", "freight car", "truck", "bus", "van"]
SCENES = {
    "train": {"Day": 6519, "Night": 7306, "Dark night": 3894, "Unknown": 271},
    "val": {"Day": 593, "Night": 541, "Dark night": 321, "Unknown": 14},
}
UNION_BOXES = {"train": 211356, "val": 15480}


def nighttime_splits(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["split"] for r in rows} != set(SCENES):
        raise ValueError("Expected train and val splits only.")
    splits = {}
    for split, counts in SCENES.items():
        population = [r for r in rows if r["split"] == split]
        if Counter(r["scene"] for r in population) != counts:
            raise ValueError(f"Unexpected {split} illumination counts. Expected {counts}.")
        if {r["stem"] for r in population} != {f"{i:05d}" for i in range(1, len(population) + 1)}:
            raise ValueError(f"Missing or duplicate {split} stems.")
        splits[split] = sorted(r["stem"] for r in population if r["scene"] in NIGHT_SCENES)
    return splits


def prepare_data(root: Path, output: Path, paired: bool) -> Path:
    splits = nighttime_splits(ROOT / "illumination_levels" / "trainval_levels.csv")
    manifests = {
        "train": resolve_images(root / "train/rgb/images", splits["train"]),
        "val": resolve_images(root / "val/rgb/images", splits["val"]),
    }
    if paired:
        manifests["ir_train"] = resolve_images(root / "train/ir/images", splits["train"])
    output.mkdir(parents=True)
    data = {"path": str(output), "names": NAMES}
    for key, images in manifests.items():
        manifest = output / f"{key}.txt"
        manifest.write_text("\n".join(images) + "\n", encoding="utf-8")
        data[key] = str(manifest)
    path = output / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


class NightTrainer(DetectionTrainer):
    def _build_train_pipeline(self):
        if self.batch_size != RECIPE["batch"]:
            raise RuntimeError("Automatic batch reduction would change the training recipe.")
        super()._build_train_pipeline()

    def build_dataset(self, img_path, mode="train", batch=None):
        rgb = super().build_dataset(img_path, mode, batch)
        boxes = sum(len(label["cls"]) for label in rgb.labels)
        expected = SCENES[mode]
        if len(rgb) != sum(expected[s] for s in NIGHT_SCENES) or boxes != UNION_BOXES[mode]:
            raise ValueError(f"Check {mode} RGB images and union labels. Loaded {len(rgb)} images and {boxes} boxes.")
        if mode != "train" or "ir_train" not in self.data:
            return rgb
        # Ultralytics samples files for a speed check. Keep the RGB augmentation stream unchanged.
        state = random.getstate()
        ir = super().build_dataset(self.data["ir_train"], mode, batch)
        random.setstate(state)
        allow_full_augmentation()
        return DualLabelRGBIRDataset(rgb, ir)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if "strong_img" in batch:
            batch["strong_img"] = batch["strong_img"].float() / 255
        return batch

    def _setup_train(self):
        super()._setup_train()
        if self.device.type == "cuda" and not self.amp:
            raise RuntimeError("The CUDA training recipe requires AMP.")
        if "ir_train" in self.data:
            cfg = dict(
                method_variant="MV_H", campaign_arm="MV_H", target_source="privileged_view_self",
                log_every_batches=RECIPE["log_every_batches"],
            )
            criterion = make_type(None, cfg)
            self.model.criterion = criterion(self.model.init_criterion(), None, None, cfg, "weight0", self, False)

    # The paper fixes the endpoint. Skip model selection and Ultralytics' FP16 conversion.
    def validate(self):
        return {}, 0.0

    def save_model(self):
        export_last(self, self.save_dir)
        return True

    def final_eval(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Prepared DroneVehicle directory (docs/data.md).")
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--method", choices=("pmv", "rgb"), default="pmv")
    parser.add_argument("--output", type=Path, required=True, help="New run directory.")
    parser.add_argument("--seed", type=int, default=RECIPE["seed"])
    parser.add_argument("--device", default="0", help="Single CUDA device id or cpu.")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Provide local COCO-pretrained YOLO11n weights at {args.weights} or use --weights.")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a new output directory. {output} already exists.")
    if args.device != "cpu" and not args.device.isdigit():
        parser.error("Specify one CUDA device number or cpu.")
    data = prepare_data(args.data_root, output, paired=args.method == "pmv")
    overrides = {k: v for k, v in RECIPE.items() if k in DEFAULT_CFG_DICT}
    overrides.update(RECIPE["augmentation"])
    overrides.update(
        model=str(args.weights.resolve()), data=str(data), device=args.device, seed=args.seed,
        project=str(output.parent), name=output.name, exist_ok=True, plots=False, val=False,
        save=False, channels_last=False,
    )
    trainer = NightTrainer(overrides=overrides)
    trainer.add_callback("on_train_epoch_start", lambda t: restart_epoch_loader(t.train_loader, t.args.seed, t.epoch))
    # Drop the validator's placeholder columns before every CSV row, including the final epoch.
    trainer.add_callback("on_train_epoch_end", lambda t: t.metrics.clear())
    trainer.train()


if __name__ == "__main__":
    main()
