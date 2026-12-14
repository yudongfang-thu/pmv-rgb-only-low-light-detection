import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import eval_test_night as evaluator


class TestNightEvaluation(unittest.TestCase):
    def test_released_csv_without_model_dependencies(self):
        output = subprocess.check_output(
            [sys.executable, "-B", "-S", evaluator.__file__, "--verify-csv-only"], text=True
        )
        summary = json.loads(output)
        self.assertEqual(summary["total_test_rows"], 8980)
        self.assertEqual(
            summary["counts"], {"nighttime_all": 5970, "night": 4901, "dark_night": 1069, "unanimous_night": 4997}
        )

    def test_truncated_and_duplicate_rows(self):
        levels = Path(evaluator.__file__).parents[1] / "illumination_levels" / "test_levels.csv"
        rows = levels.read_text(encoding="utf-8").splitlines(keepends=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "levels.csv"
            path.write_text("".join(rows[:-1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "8980"):
                evaluator.load_test_levels(path)
            rows[2] = rows[1]
            path.write_text("".join(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stem"):
                evaluator.load_test_levels(path)

    def test_duplicate_image_stem(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "00001.jpg").touch()
            (Path(tmp) / "00001.png").touch()
            with self.assertRaisesRegex(ValueError, "00001"):
                evaluator.resolve_images(Path(tmp), ["00001"])

    def test_rgb_only_ground_truth_rejected(self):
        model = Mock()
        model.val.return_value.nt_per_class = [84620, 2516, 3399, 2972, 2563]
        args = SimpleNamespace(output=Path("out"), imgsz=640, batch=1, workers=0, device="cpu")
        yaml = SimpleNamespace(safe_dump=json.dumps)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, yaml=yaml):
            with self.assertRaisesRegex(ValueError, "115321.*96070"):
                evaluator.run_subset_val(model, {"names": []}, [], args, Path(tmp), "nighttime_all")
        self.assertEqual(model.val.call_args.kwargs["project"], str(args.output.absolute() / "ultralytics"))
