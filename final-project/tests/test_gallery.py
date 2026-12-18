"""Privacy and evaluation boundaries for the gallery. Only synthetic data is used."""

from io import BytesIO
import sys
from pathlib import Path
import unittest
from base64 import b64decode
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from PIL import Image
except ImportError:
    raise unittest.SkipTest("Install Pillow to run the gallery tests")

from private_gallery import FrozenModels, Gallery, VIEWS, render_scene


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.gallery = Gallery.__new__(Gallery)
        self.gallery.keys = ("S06_IMG001",)
        self.gallery.by_photo = {"S06_IMG001": [
            {"sample_id": str(i), "image_id": "S06_IMG001", "split": "test"} for i in range(3)
        ]}
        self.gallery.saved = {str(i): {"chair_only": "available", "chair_and_table": "occupied"}
                              for i in range(3)}
        self.gallery.models = None

    def test_saved_labels_without_model_or_invented_confidence(self):
        with patch("private_gallery.FrozenModels", side_effect=AssertionError("Unexpected model load")):
            result = self.gallery.predictions(0)
        for view in VIEWS:
            for i, pred in enumerate(result[view]):
                self.assertEqual(pred["label"], self.gallery.saved[str(i)][view])
                self.assertIsNone(pred["confidence"])

    def test_never_fall_back_to_inference(self):
        self.gallery.saved.clear()
        self.gallery.models = Mock()
        with self.assertRaises(KeyError):
            self.gallery.predictions(0)
        self.gallery.models.predict.assert_not_called()

    def test_reject_test_seats_even_when_relabeled(self):
        model = FrozenModels.__new__(FrozenModels)
        for split in ("test", "validation"):
            with self.assertRaises(ValueError):
                model.predict([{"image_id": "S06_IMG001", "split": split}])

    def test_indices_are_not_paths(self):
        for value in (-1, True, 1, "../data", 0.0, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.gallery.key(value)

    def test_display_mask_and_metadata_removal(self):
        stream = BytesIO()
        exif = Image.Exif()
        exif[270] = "synthetic description"
        Image.new("RGB", (1120, 840), "white").save(stream, format="JPEG", exif=exif)
        polygons = [[(200, 300), (600, 300), (600, 500), (200, 500)]]
        uri = render_scene(stream.getvalue(), polygons)
        with Image.open(BytesIO(b64decode(uri.split(",")[1]))) as result:
            self.assertEqual(result.size, (1824, 912))
            self.assertFalse(result.getexif())
            self.assertLess(max(result.getpixel((10, 10))), 80)
            self.assertGreater(min(result.getpixel((400, 400))), 240)
