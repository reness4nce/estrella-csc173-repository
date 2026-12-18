"""Shared, standard-library input checks for the frozen SeatSense splits."""

from collections import Counter
import csv
import json
from pathlib import Path, PurePosixPath

VIEWS = ("chair_only", "chair_and_table")
TRAIN_VAL = {"train": 120, "validation": 30}
TEST = {"test": 30}
MAIN_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "training_main.json"
STAGE_FIELDS = (
    "sample_id", "image_id", "seat_id", "split", "occupancy_label",
    "belongings_location", "chair_only_path", "chair_and_table_path",
)


def load_protocol(path=MAIN_CONFIG):
    return json.loads(path.read_text(encoding="utf-8"))


def read_manifest(path, fields=STAGE_FIELDS):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        missing = set(fields) - set(header)
        if missing:
            raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")
        if len(header) != len(set(header)):
            raise ValueError("Duplicate manifest columns")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("Manifest row length differs from header")
    return rows


def photo_inventory(config):
    # Original stage CSVs encode the session in image_id and omit session_id.
    groups = {"train": config["train_sessions"],
              "validation": [config["validation_session"]], "test": [config["test_session"]]}
    sessions = [s for group in groups.values() for s in group]
    if len(sessions) != 6 or set(sessions) != {f"session_{i:02}" for i in range(1, 7)}:
        raise ValueError("The six configured sessions must be distinct and complete")
    return {f"S{session[-2:]}_IMG{i:03}": (session, split)
            for split, group in groups.items() for session in group for i in range(1, 11)}


def check_test_metadata(rows):
    # Mirror the frozen evaluation's inventory check before TensorFlow is loaded.
    subset = Counter()
    flagged = 0
    for row in rows:
        flag = row.get("brown_booklet")
        if flag not in ("0", "1"):
            raise ValueError("Test rows require brown_booklet = 0 or 1")
        table_only = row["belongings_location"] == "table_only"
        if table_only:
            subset[row["occupancy_label"]] += 1
        if flag == "1":
            if not table_only or row["occupancy_label"] != "occupied":
                raise ValueError("brown_booklet requires an occupied table-only seat")
            flagged += 1
    if subset != {"occupied": 6, "with_belongings": 2} or flagged != 3:
        raise ValueError("Test table-only counts or brown_booklet total differ from frozen inventory")


def validate_rows(rows, config, permitted, root=None, *, views=VIEWS, require_flags=True):
    """Validate a complete manifest. With a root, also check its crop files."""
    inventory = photo_inventory(config)
    classes = config["classes"]
    if len(classes) != 3 or set(classes) != {"available", "occupied", "with_belongings"}:
        raise ValueError("Expected the three SeatSense occupancy classes")
    counts = Counter(row["split"] for row in rows)
    if counts != permitted:
        raise ValueError(f"Unexpected split counts: {dict(counts)} (expected {permitted})")
    seen = set()
    for row in rows:
        image, seat, sample = row["image_id"], row["seat_id"], row["sample_id"]
        if image not in inventory:
            raise ValueError(f"Unknown image_id: {image}")
        session, split = inventory[image]
        if row.get("session_id", session) != session or row["split"] != split:
            raise ValueError(f"{image} must belong to {session} / {split}")
        if seat not in ("1", "2", "3") or sample != f"{image}_seat_{seat}" or sample in seen:
            raise ValueError(f"Invalid or duplicate sample: {sample}")
        seen.add(sample)
        label, location = row["occupancy_label"], row["belongings_location"]
        if label not in classes:
            raise ValueError(f"Invalid occupancy_label for {sample}")
        if location not in ("none", "chair_only", "table_only", "both"):
            raise ValueError(f"Invalid belongings_location for {sample}")
        if (label == "available" and location != "none") or (label == "with_belongings" and location == "none"):
            raise ValueError(f"Contradictory belongings_location for {sample}")
        for view in views:
            path = PurePosixPath("data", "processed", view, f"{sample}.jpg")
            if row[f"{view}_path"] != path.as_posix():
                raise ValueError(f"Invalid {view} path for {sample}")
            if root is not None and not root.joinpath(*path.parts).is_file():
                raise ValueError(f"Missing {view} crop for {sample}")
    expected = {f"{image}_seat_{seat}" for image, (_, split) in inventory.items()
                if split in permitted for seat in (1, 2, 3)}
    if seen != expected:
        raise ValueError("Expected exactly three seats for every configured photo")
    if "test" in permitted and require_flags:
        check_test_metadata([row for row in rows if row["split"] == "test"])
