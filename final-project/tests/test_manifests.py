"""Run with python -B -m unittest discover -s tests. No photographs or ML dependencies."""

import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from prepare_stages import prepare_stages
from run_main_experiment import read_rows
from run_sensitivity import read_inputs
from seat_manifest import TEST, TRAIN_VAL, VIEWS, load_protocol, validate_rows


def synthetic_rows():
    for session in range(1, 7):
        split = "train" if session <= 4 else "validation" if session == 5 else "test"
        for i in range(30):
            image = f"S{session:02}_IMG{i // 3 + 1:03}"
            seat = str(i % 3 + 1)
            sample = f"{image}_seat_{seat}"
            label = "occupied" if i < 6 else "with_belongings" if i in (6, 7, 22) else "available"
            location = "table_only" if i < 8 else "chair_only" if i == 22 else "none"
            yield dict(sample_id=sample, image_id=image, seat_id=seat, split=split,
                       occupancy_label=label, belongings_location=location,
                       **{f"{v}_path": f"data/processed/{v}/{sample}.jpg" for v in VIEWS})


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.config = load_protocol()
        self.rows = list(synthetic_rows())
        self.dev = self.rows[:150]
        self.test = [dict(r, brown_booklet=str(int(i < 3))) for i, r in enumerate(self.rows[150:])]

    def test_session_mapping_and_optional_session_id(self):
        validate_rows(self.dev, self.config, TRAIN_VAL)
        self.dev[0]["session_id"] = "session_02"
        with self.assertRaisesRegex(ValueError, "session_01"):
            validate_rows(self.dev, self.config, TRAIN_VAL)
        self.dev[0].pop("session_id")
        self.config.update(validation_session="session_06", test_session="session_05")
        with self.assertRaisesRegex(ValueError, "session_05"):
            validate_rows(self.dev, self.config, TRAIN_VAL)

    def test_validation_disguised_as_test_and_swapped_train_rows(self):
        impostors = [dict(r, split="test", brown_booklet=str(int(i < 3)))
                     for i, r in enumerate(self.dev[-30:])]
        with self.assertRaisesRegex(ValueError, "validation"):
            validate_rows(impostors, self.config, TEST)
        self.dev[0]["split"], self.dev[-1]["split"] = "validation", "train"
        with self.assertRaisesRegex(ValueError, "session_01"):
            validate_rows(self.dev, self.config, TRAIN_VAL)

    def test_bad_identity_label_location_and_path(self):
        for field, value in [("occupancy_label", "unknown"), ("image_id", "S01_IMG011"),
                             ("sample_id", "bad"), ("seat_id", "4"), ("belongings_location", ""),
                             ("chair_only_path", "../wrong.jpg")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_rows([dict(self.dev[0], **{field: value}), *self.dev[1:]], self.config, TRAIN_VAL)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_rows([self.dev[1], *self.dev[1:]], self.config, TRAIN_VAL)

    def test_booklet_and_subset(self):
        validate_rows(self.test, self.config, TEST)
        for index, change in [(0, {"brown_booklet": "0"}), (0, {"brown_booklet": ""}),
                              (0, {"brown_booklet": "true"}), (6, {"brown_booklet": "1"}),
                              (8, {"brown_booklet": "1"}), (7, {"belongings_location": "both"}),
                              (7, {"occupancy_label": "available"})]:
            rows = [r.copy() for r in self.test]
            rows[index].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_rows(rows, self.config, TEST)
        self.test[0].pop("brown_booklet")
        with self.assertRaisesRegex(ValueError, "brown_booklet"):
            validate_rows(self.test, self.config, TEST)

    def test_stage_round_trip_and_rejections(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "stages"
            labels = root / "data/labels.csv"
            reference = root / "reference.csv"
            for row in self.rows:
                for view in VIEWS:
                    path = root / row[f"{view}_path"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            write_csv(labels, self.rows)
            write_csv(reference, self.rows[150:])
            with self.assertRaisesRegex(ValueError, "brown_booklet"):
                prepare_stages(root, reference, out, self.config)
            wrong = [row.copy() for row in self.test]
            wrong[-1]["occupancy_label"] = "occupied"
            write_csv(reference, wrong)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                prepare_stages(root, reference, out, self.config)
            self.assertFalse(out.exists())
            write_csv(reference, self.test[::-1])
            prepare_stages(root, reference, out, self.config)
            with self.assertRaises(FileExistsError):
                prepare_stages(root, reference, out, self.config)
            for name, counts, expected in [("train-validation", TRAIN_VAL, self.dev), ("test", TEST, self.test)]:
                stage = out / name
                self.assertEqual(read_rows(stage, stage / "data/labels.csv", counts), expected)
            dev = out / "train-validation"
            sensitivity = PROJECT / "configs/training_sensitivity.json"
            _, training, validation = read_inputs(sensitivity, dev / "data/labels.csv", dev)
            self.assertEqual((len(training), len(validation)), (120, 30))
            self.dev[0]["occupancy_label"] = "invalid"
            write_csv(dev / "data/labels.csv", self.dev)
            with self.assertRaisesRegex(ValueError, "occupancy_label"):
                read_inputs(sensitivity, dev / "data/labels.csv", dev)
            (out / "test" / self.test[0]["chair_and_table_path"]).unlink()
            with self.assertRaisesRegex(ValueError, "Missing chair_and_table"):
                read_rows(out / "test", out / "test/data/labels.csv", TEST)
