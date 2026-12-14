import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from scripts import train_night as train


class TestNightTraining(unittest.TestCase):
    def test_released_training_populations(self):
        splits = train.nighttime_splits(train.ROOT / "illumination_levels/trainval_levels.csv")
        self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 11200, "val": 862})

    def test_split_local_image_ids_and_training_only_infrared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = {"train": ["00001"], "val": ["00001"]}
            for folder in ("train/rgb", "val/rgb"):
                (root / folder / "images").mkdir(parents=True)
                (root / folder / "images/00001.jpg").touch()
            with patch.object(train, "nighttime_splits", return_value=splits):
                rgb = yaml.safe_load(train.prepare_data(root, root / "rgb", paired=False).read_text())
                self.assertNotIn("ir_train", rgb)
                self.assertNotIn("test", rgb)
                (root / "train/ir/images").mkdir(parents=True)
                (root / "train/ir/images/00001.jpg").touch()
                pmv = yaml.safe_load(train.prepare_data(root, root / "pmv", paired=True).read_text())
                for key, folder in (("train", "train/rgb"), ("val", "val/rgb"), ("ir_train", "train/ir")):
                    self.assertEqual(Path(pmv[key]).read_text().strip(), str(root / folder / "images/00001.jpg"))
