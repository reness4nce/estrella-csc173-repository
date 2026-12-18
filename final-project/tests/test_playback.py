"""Regression checks for local playback. Never run inference or open a camera image."""

import ast
import base64
import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    from private_gallery import PlaybackGallery, VIEWS
except ModuleNotFoundError as exc:
    if exc.name != "PIL":
        raise
    raise unittest.SkipTest("Install Pillow to test gallery playback") from exc


def assignment(cell, key):
    for stmt in ast.parse("".join(cell["source"])).body:
        if isinstance(stmt, ast.Assign) and getattr(stmt.targets[0], "id", "") == key:
            return json.loads(ast.literal_eval(stmt.value.args[0]))
    raise AssertionError(f"Missing playback data: {key}")


@unittest.skipUnless((ROOT / "results/final_evaluation.json").exists() and
                     (ROOT / "data/labels.csv").exists() and
                     (ROOT / "notebooks/05_seatsense_demo.ipynb").exists(),
                     "Private SeatSense checkout required")
class PlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = ROOT / "notebooks/05_seatsense_demo.ipynb"
        cls.setup = json.loads(notebook.read_bytes())["cells"][1]
        cls.gallery = PlaybackGallery(ROOT)

    def test_all_saved_records_match_labels_and_both_models(self):
        saved = assignment(self.setup, "PLAYBACK")
        with (ROOT / "data/labels.csv").open(encoding="utf-8-sig", newline="") as f:
            test = {row["sample_id"]: row["occupancy_label"] for row in csv.DictReader(f)
                    if row["split"] == "test"}
        records = json.loads((ROOT / "results/final_evaluation.json").read_bytes())["predictions"]
        self.assertEqual(len(test), 30)
        self.assertEqual(len(records), len(test))
        self.assertEqual(set(test), {p["sample_id"] for p in records})
        self.assertEqual(list(saved), [f"{i:02}" for i in range(1, 11)])
        self.assertTrue(all(len(v) == 3 for v in saved.values()))
        for row in records:
            key = row["sample_id"]
            image, seat = key.split("_seat_")
            self.assertEqual(saved[image[-2:]][int(seat) - 1], [test[key], *(row[v] for v in VIEWS)])

    def test_only_approved_crops_and_no_inference(self):
        cases = assignment(self.setup, "CASES")
        self.assertEqual([c["id"] for c in cases], ["S06_IMG005_seat_3", "S06_IMG007_seat_2"])
        self.assertEqual(len(self.gallery.approved), 2)
        expected = {c["photo"]: c for c in cases}
        with patch("private_gallery.FrozenModels", side_effect=AssertionError("Model load")), \
                patch.object(self.gallery, "scene", side_effect=AssertionError("Clear scene")):
            self.assertEqual(self.gallery.strip(6), [])
            for index in range(50, 60):
                frame = self.gallery.frame(index)
                self.assertEqual(set(frame), {"split", "truth", "approved"})
                self.assertEqual(frame["split"], "test")
                key = self.gallery.key(index)[-2:]
                for view, seats in self.gallery.predictions(index).items():
                    self.assertEqual(len(seats), 3)
                    for i, seat in enumerate(seats, 1):
                        sample = self.gallery.key(index) + "_seat_" + str(i)
                        self.assertEqual(seat, {"label": self.gallery.saved[sample][view], "confidence": None})
                if key not in expected:
                    self.assertIsNone(frame["approved"])
                    continue
                case = expected[key]
                self.assertEqual(frame["approved"]["seat"], case["seat"])
                self.assertEqual(frame["approved"]["src"], "data:image/jpeg;base64," + case["jpeg"])
                digest = hashlib.sha256(base64.b64decode(case["jpeg"], validate=True)).hexdigest()
                self.assertEqual(digest, self.gallery.approved[case["id"]])

    def test_forbidden_playback_requests_fail_closed(self):
        for i in (-1, 0, 49, 60, True, "54"):
            for endpoint in (self.gallery.frame, self.gallery.predictions):
                with self.subTest(i=i), self.assertRaises(ValueError):
                    endpoint(i)
        with self.assertRaises(ValueError):
            self.gallery.strip(5)
        with self.assertRaises(ValueError):
            self.gallery.scene("S06_IMG005")
        with patch.dict(self.gallery.approved, {"S06_IMG005_seat_3": "invalid"}):
            with self.assertRaisesRegex(ValueError, "Unverified"):
                self.gallery.frame(54)
