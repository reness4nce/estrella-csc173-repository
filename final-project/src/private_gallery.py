"""SeatSense local gallery. No uploads, notebook outputs, or exported clear photos."""

import argparse
from base64 import b64encode
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import sys
from threading import Lock

from PIL import Image, ImageDraw, ImageOps

from seat_manifest import TRAIN_VAL, TEST, VIEWS, read_manifest, validate_rows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Coordinates in the original 1120 x 840 alignment canvas. The browser receives
# a two-times-resolution study scene, never the full camera file.
WINDOW = (96, 219, 1008, 675)


def image_uri(payload):
    return "data:image/jpeg;base64," + b64encode(payload).decode("ascii")


def render_scene(payload, polygons, small=False):
    """Keep the desk and chairs sharp, omit the surrounding room and EXIF."""
    scale = 0.25 if small else 2
    with Image.open(BytesIO(payload)) as source:
        source.seek(0)
        if small:
            source.draft("RGB", (560, 420))
        photo = ImageOps.exif_transpose(source).convert("RGB")
    w, h = photo.size
    if w * 3 != h * 4:
        raise ValueError("Unexpected camera aspect ratio")
    left, top, right, bottom = WINDOW
    box = (left*w/1120, top*h/840, right*w/1120, bottom*h/840)
    size = (round((right-left)*scale), round((bottom-top)*scale))
    scene = photo.resize(size, Image.Resampling.LANCZOS, box=box)
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    for poly in polygons:
        draw.polygon([((x-left)*scale, (y-top)*scale) for x, y in poly], fill=255)
    clean = Image.new("RGB", size, "#192e38")
    clean.paste(scene, mask=mask)
    out = BytesIO()
    clean.save(out, format="JPEG", quality=82 if small else 95, subsampling=0)
    return image_uri(out.getvalue())


class FrozenModels:
    """Use only the saved, preprocessed JPEGs from development sessions."""

    def __init__(self, root, training):
        from run_main_experiment import setup, make_head
        self.root = root
        self.classes = training["classes"]
        self.tf, self.np, self.backbone = setup(training["seed"])
        self.heads = {}
        with self.np.load(root / "models/seatsense_heads.npz", allow_pickle=False) as weights:
            for view in VIEWS:
                kernel, bias = weights[view + "_kernel"], weights[view + "_bias"]
                head = make_head(self.tf, kernel.shape[0], len(self.classes))
                head.set_weights([kernel, bias])
                self.heads[view] = head

    def predict(self, rows):
        if any(r["split"] not in TRAIN_VAL or r["image_id"].startswith("S06_") for r in rows):
            raise ValueError("Live prediction is restricted to Sessions 01-05")
        from run_main_experiment import features_for
        result = {}
        for view in VIEWS:
            features = features_for(self.tf, self.np, self.backbone, self.root, rows, view, 3)
            probs = self.heads[view](features, training=False).numpy()
            result[view] = [{"label": self.classes[int(p.argmax())], "confidence": float(p.max())}
                            for p in probs]
        return result


class Gallery:
    def __init__(self, root=ROOT):
        self.root = root
        def load(name):
            return json.loads((root / name).read_bytes())

        self.training = load("models/training_results.json")
        report = load("results/final_evaluation.json")
        config = load("configs/training_main.json")
        roi = load("configs/roi_config.json")
        self.audit = load("results/dataset_audit.json")["images"]
        checkpoint = sha256((root / "models/seatsense_heads.npz").read_bytes()).hexdigest()
        if not (checkpoint == report["heads_sha256"] == self.training["heads_sha256"]
                and self.training["classes"] == report["class_order"] == config["classes"]
                and self.training["seed"] == report["seed"] == config["primary_seed"]
                and self.training["settings"] == config["training"]
                and config["test_session"] == "session_06"):
            raise ValueError("Frozen checkpoint or protocol mismatch")
        rows = read_manifest(root / "data/labels.csv")
        validate_rows(rows, config, TRAIN_VAL | TEST, root, require_flags=False)
        self.by_photo = {}
        for row in sorted(rows, key=lambda r: r["sample_id"]):
            self.by_photo.setdefault(row["image_id"], []).append(row)
        self.photos = roi["photos"]
        self.chairs = [seat["chair_polygon"] for seat in roi["seats"]]
        if set(self.by_photo) != set(self.photos) or set(self.photos) != set(self.audit):
            raise ValueError("Camera inventory and crop manifest differ")
        self.keys = tuple(self.by_photo)
        for key in self.keys:
            path = PurePosixPath(self.photos[key]["relative_path"])
            if path.parts[:2] != ("data", "raw") or ".." in path.parts or "\\" in str(path):
                raise ValueError("Invalid camera file path")
            if not (root / path).resolve().is_relative_to((root / "data/raw").resolve()):
                raise ValueError("Camera file outside the gallery")
        self.saved = {p["sample_id"]: p for p in report["predictions"]}
        test = {r["sample_id"]: r for r in rows if r["split"] == "test"}
        if set(test) != set(self.saved) or len(report["predictions"]) != len(test):
            raise ValueError("Incomplete or duplicate saved test predictions")
        for sample, row in test.items():
            p = self.saved[sample]
            if (p["occupancy_label"] != row["occupancy_label"]
                    or p["table_only"] != (row["belongings_location"] == "table_only")
                    or any(p[v] not in config["classes"] for v in VIEWS)):
                raise ValueError("Frozen prediction and label mismatch")
        self.models = None
        self.lock = Lock()

    def key(self, index):
        if type(index) is not int or not 0 <= index < len(self.keys):
            raise ValueError("Choose a valid photo")
        return self.keys[index]

    def scene(self, key, small=False):
        info = self.photos[key]
        data = (self.root / info["relative_path"]).read_bytes()
        if sha256(data).hexdigest() != self.audit[key]["sha256"]:
            raise ValueError("Source photo does not match the dataset audit")
        return render_scene(data, self.chairs + info["tabletop_polygons"], small)

    @lru_cache(maxsize=6, typed=True)
    def strip(self, session):
        if type(session) is not int or not 1 <= session <= 6:
            raise ValueError("Choose a valid session")
        return [self.scene(self.key(i), True) for i in range(10*session-10, 10*session)]

    @lru_cache(maxsize=4, typed=True)
    def frame(self, index):
        key = self.key(index)
        rows = self.by_photo[key]
        crops = {view: [image_uri((self.root / row[view + "_path"]).read_bytes())
                        for row in rows] for view in VIEWS}
        return {"scene": self.scene(key), "crops": crops,
                "split": rows[0]["split"], "truth": [row["occupancy_label"] for row in rows]}

    @lru_cache(maxsize=60, typed=True)
    def predictions(self, index):
        rows = self.by_photo[self.key(index)]
        if rows[0]["split"] == "test":
            # No TensorFlow import, model call, or confidence estimate on Session 06.
            return {view: [{"label": self.saved[r["sample_id"]][view], "confidence": None}
                           for r in rows] for view in VIEWS}
        with self.lock:
            if self.models is None:
                self.models = FrozenModels(self.root, self.training)
            return self.models.predict(rows)


class PlaybackGallery(Gallery):
    """Restrict browser responses to saved test labels and two approved model inputs."""

    approved = {
        "S06_IMG005_seat_3": "849c7fa141f45931bc555199be3fbcf6eb5143ae457a2cca58de6a3597f248ab",
        "S06_IMG007_seat_2": "1f58dc7b91c9bd8fea722100d6dbef691319a2670d5531f265448fa08d4a3a21",
    }

    def key(self, index):
        key = super().key(index)
        if not key.startswith("S06_") or any(row["split"] != "test" for row in self.by_photo[key]):
            raise ValueError("Playback is restricted to Session 06.")
        return key

    def scene(self, key, small=False):
        raise ValueError("Clear scenes are unavailable during playback.")

    def strip(self, session):
        if type(session) is not int or session != 6:
            raise ValueError("Playback is restricted to Session 06.")
        return []  # Numbered buttons only. Never provide private thumbnails.

    def frame(self, index):
        rows = self.by_photo[self.key(index)]
        approved = None
        for seat, row in enumerate(rows, 1):
            digest = self.approved.get(row["sample_id"])
            if digest is None:
                continue
            path = (self.root / row["chair_and_table_path"]).resolve()
            if not path.is_relative_to((self.root / "data/processed/chair_and_table").resolve()):
                raise ValueError("Invalid playback crop location.")
            payload = path.read_bytes()
            if sha256(payload).hexdigest() != digest:
                raise ValueError("Unverified playback image.")
            approved = {"seat": seat, "src": image_uri(payload)}
        return {"split": "test", "truth": [row["occupancy_label"] for row in rows],
                "approved": approved}


def build_app(gallery):
    import gradio as gr

    def fetch_frame(index):
        return gallery.frame(index)

    def fetch_strip(session):
        return gallery.strip(session)

    def fetch_predictions(index):
        return gallery.predictions(index)

    playback = isinstance(gallery, PlaybackGallery)
    markup = (HERE / "gallery_ui.html").read_text(encoding="utf-8")
    if playback:
        markup = markup.replace('id="ss"', 'id="ss" class="ss-playback"')
    with gr.Blocks(title="SeatSense | Private gallery", analytics_enabled=False) as app:
        gr.HTML(
            value=markup,
            js_on_load=(HERE / "gallery_ui.js").read_text(encoding="utf-8"),
            server_functions=[fetch_frame, fetch_strip, fetch_predictions],
            apply_default_css=False, buttons=[], elem_id="seat-gallery",
        )
    return app


def launch(gallery, password, *, inbrowser=True, prevent_thread_lock=False):
    if "google.colab" in sys.modules or any(os.environ.get(k) for k in
            ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "SPACE_ID")):
        raise RuntimeError("Use a local terminal for the private gallery.")
    if not password:
        raise ValueError("A session password is required")
    os.environ.update(GRADIO_ANALYTICS_ENABLED="False", GRADIO_SHARE="False",
                      GRADIO_RUN_HISTORY="False", HF_HUB_DISABLE_TELEMETRY="1")
    app = build_app(gallery)
    app.launch(
        server_name="127.0.0.1", share=False, inline=False, inbrowser=inbrowser,
        auth=("seatsense", password), auth_message="SeatSense · Private gallery<br>Use the temporary password in the local terminal.",
        blocked_paths=[str(ROOT)], allowed_paths=[], run_history=False, enable_monitoring=False,
        footer_links=[], show_error=False, ssr_mode=False, pwa=False, mcp_server=False,
        prevent_thread_lock=prevent_thread_lock,
        css=(HERE / "gallery_ui.css").read_text(encoding="utf-8"),
    )
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Print the local URL without opening it")
    parser.add_argument("--playback", action="store_true",
                        help="Session 06 saved predictions and approved pixelated crops only")
    args = parser.parse_args()
    gallery = PlaybackGallery() if args.playback else Gallery()
    password = secrets.token_urlsafe(9)
    print("SeatSense | Session 06 playback" if args.playback else "SeatSense | 60 private photos | Local access only")
    print("Username: seatsense\nTemporary password:", password, flush=True)
    print("Keep this window private. Press Ctrl+C to stop the gallery.", flush=True)
    launch(gallery, password, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
