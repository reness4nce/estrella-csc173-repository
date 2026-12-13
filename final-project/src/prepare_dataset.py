import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import shutil

from PIL import Image, ImageChops, ImageDraw, ImageOps


CLASSES = ("available", "occupied", "with_belongings")
LOCATIONS = ("none", "chair_only", "table_only", "both")
VIEWS = ("chair_only", "chair_and_table")
FRAME = (1120, 840)
CROP_SIZE = (224, 224)
PADDING = (32, 46, 62)
TABLE_BLOCK = 14
POSITIONS = ("left", "center", "right")
CHAIRS = (
    ((200, 367), (438, 367), (438, 642), (120, 642), (120, 446), (200, 416)),
    ((443, 367), (675, 367), (675, 651), (443, 651)),
    ((680, 394), (977, 394), (977, 649), (680, 649)),
)
ENVELOPES = ((116, 232, 484, 657), (418, 232, 700, 657), (620, 232, 989, 657))
STRIPS = ((0.008, 0.328), (0.338, 0.662), (0.672, 0.992))
TABLE_DEPTH = (0.014, 0.988)
REFERENCE_IMAGES = ("S01_IMG001", "S04_IMG010")
TABLE_OVERHANG = {"S02_IMG008_seat_2": "A strap from the tabletop backpack enters the chair-only region."}

LABEL_FIELDS = (
    "sample_id", "image_id", "session_id", "seat_id", "seat_position", "occupancy_label",
    "belongings_location", "description", "verification_status", "split",
    "chair_only_path", "chair_and_table_path", "comparison_note",
)
SPLIT_FIELDS = ("image_id", "session_id", "relative_path", "split", "review_status")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def interpolate(a, b, fraction):
    return tuple(x + (y - x) * fraction for x, y in zip(a, b))


def table_point(corners, across, depth):
    rear_left, rear_right, front_right, front_left = corners
    rear = interpolate(rear_left, rear_right, across)
    front = interpolate(front_left, front_right, across)
    return tuple(round(value) for value in interpolate(rear, front, depth))


def table_sections(corners):
    rear, front = TABLE_DEPTH
    return [
        [
            table_point(corners, left, rear), table_point(corners, right, rear),
            table_point(corners, right, front), table_point(corners, left, front),
        ]
        for left, right in STRIPS
    ]


def build_config(labels, alignments, validation_note):
    if list(alignments["canvas"]) != list(FRAME):
        raise ValueError("Alignment canvas differs from the approved preview")
    source_ids = {row["image_id"] for row in labels}
    if source_ids != set(alignments["photos"]):
        raise ValueError("Aligned photo IDs do not match the confirmed collection")
    photos = {}
    for row in labels:
        image_id = row["image_id"]
        match = alignments["photos"][image_id]
        corners = match.get("corners")
        if not isinstance(corners, list) or len(corners) != 4 or any(len(point) != 2 for point in corners):
            raise ValueError(f"Incomplete tabletop alignment for {image_id}")
        if any(not 0 <= point[0] < FRAME[0] or not 0 <= point[1] < FRAME[1] for point in corners):
            raise ValueError(f"Tabletop alignment is outside the image for {image_id}")
        photos[image_id] = {
            "relative_path": row["relative_path"],
            "table_corners": corners,
            "tabletop_polygons": table_sections(corners),
            "alignment": {key: value for key, value in match.items() if key != "corners"},
        }
    return {
        "schema_version": 1,
        "coordinate_space": {
            "width": FRAME[0], "height": FRAME[1], "origin": "top_left",
            "axes": "x increases right; y increases down", "source_frame": 0,
            "normalization": "Apply EXIF orientation, then resize to this canvas without changing the 4:3 aspect ratio.",
        },
        "approved_reference_images": list(REFERENCE_IMAGES),
        "table_corner_order": ["rear_left", "rear_right", "front_right", "front_left"],
        "per_photo_table_alignment": validation_note,
        "seats": [
            {
                "seat_id": i, "position": position, "chair_polygon": chair,
                "crop_rectangle": envelope, "table_width_interval": strip,
            }
            for i, (position, chair, envelope, strip) in enumerate(zip(POSITIONS, CHAIRS, ENVELOPES, STRIPS), start=1)
        ],
        "table_depth_interval": list(TABLE_DEPTH),
        "representations": {
            "chair_only": "Keep the chair polygon and replace all other pixels with padding.",
            "chair_and_table": "Keep the identical chair pixels and add only the corresponding tabletop polygon.",
        },
        "crop_size": list(CROP_SIZE),
        "interpolation": "LANCZOS, aspect ratio preserved and centered within the output",
        "padding_rgb": list(PADDING),
        "privacy": {
            "tabletop_filter": "Mask each seat section before uniformly reducing detail with block averaging.",
            "tabletop_block_canvas_px": TABLE_BLOCK,
            "metadata": "Do not copy EXIF data into the cropped images.",
        },
        "photos": photos,
    }


def mask_for(frame, points):
    output = Image.new("L", frame, 0)
    ImageDraw.Draw(output).polygon([tuple(point) for point in points], fill=255)
    return output


def inside(box, region):
    left, top, right, bottom = box
    return region[0] <= left and region[1] <= top and right <= region[2] and bottom <= region[3]


def validate_regions(frame, seats, photos):
    chairs = [mask_for(frame, seat["chair_polygon"]) for seat in seats]
    for image_id, photo in photos.items():
        table_masks = [mask_for(frame, polygon) for polygon in photo["tabletop_polygons"]]
        if any(ImageChops.multiply(a, b).getbbox() for a, b in combinations(chairs + table_masks, 2)):
            raise ValueError(f"Some chair or tabletop polygons overlap for {image_id}")
        for seat, chair, table in zip(seats, chairs, table_masks, strict=True):
            region = ImageChops.lighter(chair, table).getbbox()
            if not region or not chair.getbbox() or not table.getbbox() or not inside(region, seat["crop_rectangle"]):
                raise ValueError(f"An empty or clipped polygon was found for {image_id}, seat {seat['seat_id']}")
    return chairs


def normalize_image(path, frame, expected_sha):
    contents = path.read_bytes()
    sha256 = hashlib.sha256(contents).hexdigest()
    if expected_sha is not None and sha256 != expected_sha:
        raise ValueError(f"The source photo changed after audit: {path.name}")
    with Image.open(BytesIO(contents)) as source:
        source.seek(0)
        orientation = source.getexif().get(274, 1)
        image_format = source.format
        original_size = source.size
        dimensions = original_size[::-1] if orientation in (5, 6, 7, 8) else original_size
        if dimensions[0]*frame[1] != dimensions[1]*frame[0]:
            raise ValueError(f"Unexpected oriented aspect ratio in {path.name}")
        source.draft("RGB", frame)
        normalized = ImageOps.exif_transpose(source).convert("RGB").resize(frame, Image.Resampling.LANCZOS)
    metadata = {
        "sha256": sha256,
        "format": image_format,
        "width": dimensions[0],
        "height": dimensions[1],
        "exif_orientation": orientation,
    }
    return normalized, metadata


def privacy_table_pixels(photo, table_mask, padding, block):
    bounds = table_mask.getbbox()
    table_pixels = photo.crop(bounds)
    local_mask = table_mask.crop(bounds)
    limited = Image.composite(table_pixels, Image.new("RGB", table_pixels.size, padding), local_mask)
    width, height = limited.size
    low_resolution = (max(1, (width+block-1)//block), max(1, (height+block-1)//block))
    average = limited.resize(low_resolution, Image.Resampling.BOX)
    return average.resize(limited.size, Image.Resampling.NEAREST), bounds


def pad_to_square(photo, size, padding):
    visible = ImageOps.contain(photo, size, Image.Resampling.LANCZOS)
    output = Image.new("RGB", size, padding)
    output.paste(visible, ((size[0]-visible.width)//2, (size[1]-visible.height)//2))
    return output


def make_pair(photo, neutral, chair, table, seat, config):
    only_chair = Image.composite(photo, neutral, chair)
    with_table = only_chair.copy()
    padding = tuple(config["padding_rgb"])
    softened, bounds = privacy_table_pixels(photo, table, padding, config["privacy"]["tabletop_block_canvas_px"])
    with_table.paste(softened, bounds, table.crop(bounds))
    difference = ImageChops.difference(only_chair, with_table)
    spill = ImageChops.multiply(difference, ImageOps.invert(table).convert("RGB"))
    if spill.getbbox():
        raise ValueError("The two views differ outside the assigned tabletop polygon")
    envelope, size = seat["crop_rectangle"], tuple(config["crop_size"])
    return tuple(pad_to_square(view.crop(envelope), size, padding) for view in (only_chair, with_table))


def prepare(source_project, bundle, config, confirmed, image_audit=None):
    frame = config["coordinate_space"]["width"], config["coordinate_space"]["height"]
    padding = tuple(config["padding_rgb"])
    seating = config["seats"]
    per_photo = config["photos"]
    if {row["image_id"] for row in confirmed} != set(per_photo):
        raise ValueError("The config and collection inventory contain different photo IDs")
    chairs = validate_regions(frame, seating, per_photo)
    metadata = {}
    label_rows = []
    split_rows = []
    neutral = Image.new("RGB", frame, padding)
    for row in confirmed:
        image_id = row["image_id"]
        path = Path(row["relative_path"])
        if path.is_absolute() or ".." in path.parts or path.parts[:2] != ("data", "raw"):
            raise ValueError(f"Invalid raw photo path: {path}")
        photo_info = per_photo[image_id]
        if path.as_posix() != photo_info["relative_path"]:
            raise ValueError(f"The configured source path changed for {image_id}")
        expected_sha = (image_audit or {}).get(image_id, {}).get("sha256")
        image, metadata[image_id] = normalize_image(source_project / path, frame, expected_sha)
        split_rows.append({
            "image_id": image_id, "session_id": row["session_id"], "relative_path": path.as_posix(),
            "split": row["split"], "review_status": "session_grouped_same_day",
        })
        for seat, chair, tabletop_polygon in zip(seating, chairs, photo_info["tabletop_polygons"], strict=True):
            number = seat["seat_id"]
            label = row[f"seat_{number}_actual_label"]
            location = row[f"seat_{number}_belongings_location"]
            status = row[f"seat_{number}_verification_status"]
            if label not in CLASSES or location not in LOCATIONS or status not in ("visually_reviewed", "user_confirmed"):
                raise ValueError(f"Unresolved ground truth for {image_id} seat {number}")
            if (label == "available" and location != "none") or (label == "with_belongings" and location == "none"):
                raise ValueError(f"Contradictory seat and belongings labels for {image_id} seat {number}")
            sample_id = f"{image_id}_seat_{number}"
            table = mask_for(frame, tabletop_polygon)
            left, right = make_pair(image, neutral, chair, table, seat, config)
            paths = {}
            for name, crop in zip(VIEWS, (left, right), strict=True):
                relative = Path("data") / "processed" / name / f"{sample_id}.jpg"
                paths[f"{name}_path"] = relative.as_posix()
                destination = bundle / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as file:
                    crop.save(file, format="JPEG", quality=94, optimize=True, subsampling=0)
            label_rows.append({
                "sample_id": sample_id,
                "image_id": image_id,
                "session_id": row["session_id"],
                "seat_id": number,
                "seat_position": seat["position"],
                "occupancy_label": label,
                "belongings_location": location,
                "description": row[f"seat_{number}_setup"],
                "verification_status": status,
                "split": row["split"],
                "comparison_note": TABLE_OVERHANG.get(sample_id, ""),
                **paths,
            })
    write_csv(bundle / "data" / "labels.csv", LABEL_FIELDS, label_rows)
    write_csv(bundle / "data" / "split_manifest.csv", SPLIT_FIELDS, split_rows)
    return label_rows, split_rows, metadata


def check_package(bundle, config, labels, splits):
    sample_ids = {row["sample_id"] for row in labels}
    photo_ids = {row["image_id"] for row in splits}
    if len(labels) != len(sample_ids) or len(splits) != len(photo_ids) or len(labels) != 3*len(splits):
        raise ValueError("Invalid sample or photo counts")
    if {row["image_id"] for row in labels} != photo_ids:
        raise ValueError("An image ID is absent from one of the manifests")
    per_image = defaultdict(set)
    image_splits = defaultdict(set)
    session_splits = defaultdict(set)
    counts_by_split = defaultdict(Counter)
    table_only_by_split = Counter()
    for row in labels:
        per_image[row["image_id"]].add(row["seat_id"])
        image_splits[row["image_id"]].add(row["split"])
        session_splits[row["session_id"]].add(row["split"])
        counts_by_split[row["split"]][row["occupancy_label"]] += 1
        table_only_by_split[row["split"]] += int(
            row["occupancy_label"] == "with_belongings" and row["belongings_location"] == "table_only"
        )
        for name in VIEWS:
            with Image.open(bundle / row[f"{name}_path"]) as crop:
                if crop.size != tuple(config["crop_size"]) or crop.getexif():
                    raise ValueError(f"Invalid crop dimensions or metadata for {row['sample_id']}")
                crop.verify()
    if any(seats != {1, 2, 3} for seats in per_image.values()):
        raise ValueError("Missing or duplicate seats in one photo")
    if any(len(values) != 1 for values in list(image_splits.values()) + list(session_splits.values())):
        raise ValueError("One photo or session crosses split boundaries")
    if any(set(counts) != set(CLASSES) for counts in counts_by_split.values()):
        raise ValueError("Some split has incomplete class coverage")
    return counts_by_split, table_only_by_split


def parse_args():
    parser = argparse.ArgumentParser(description="Reproduce paired SeatSense crops and their verified manifests.")
    parser.add_argument("--source-project", type=Path, required=True, help="Folder containing data/raw")
    parser.add_argument("--collection", type=Path, required=True, help="Confirmed photo-level CSV")
    parser.add_argument("--bundle", type=Path, required=True, help="New staging directory for the dataset")
    configs = parser.add_mutually_exclusive_group(required=True)
    configs.add_argument("--alignment", type=Path, help="Reviewed alignment JSON")
    configs.add_argument("--config", type=Path, help="Existing roi_config.json")
    parser.add_argument("--image-audit", type=Path, help="Optional image audit for source hashes and metadata")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.bundle.exists():
        raise FileExistsError("Use a new bundle directory for each dataset build")
    confirmed = read_csv(args.collection)
    audit = json.loads(args.image_audit.read_text(encoding="utf-8")) if args.image_audit else {}
    audited_images = audit.get("images", {})
    if args.config:
        config = json.loads(args.config.read_text(encoding="utf-8"))
    else:
        alignments = json.loads(args.alignment.read_text(encoding="utf-8"))
        config = build_config(confirmed, alignments, (
            "Fit each image to one of the two approved empty training references using a similarity transform "
            "from matched static fixtures around the table, floor, divider and wall. Keep the approved chair "
            "polygons fixed. Visual review covered all frames, including those with fewer automatic matches."
        ))
    validate_regions((config["coordinate_space"]["width"], config["coordinate_space"]["height"]), config["seats"], config["photos"])
    args.bundle.mkdir(parents=True, exist_ok=False)
    write_json(args.bundle / "configs" / "roi_config.json", config)
    (args.bundle / "data").mkdir()
    shutil.copyfile(args.collection, args.bundle / "data" / "collection_verified.csv")
    labels, splits, images = prepare(args.source_project, args.bundle, config, confirmed, audited_images)
    by_split, table_only = check_package(args.bundle, config, labels, splits)
    prepared_notes = {
        "photo_count": len(splits),
        "sample_count": len(labels),
        "pair_count": len(labels),
        "crop_count": len(labels) * len(VIEWS),
        "crop_dimensions": config["crop_size"],
        "class_counts_by_split": by_split,
        "table_only_with_belongings_by_split": table_only,
        "alignment": {
            "verified_photo_count": len(config["photos"]),
            "method": config["per_photo_table_alignment"],
            "reference_counts": dict(Counter(item["alignment"].get("reference", "unspecified") for item in config["photos"].values())),
            "max_per_photo_median_residual_px": max((item["alignment"].get("median_error_px", 0) for item in config["photos"].values()), default=0),
            "visually_checked_low_anchor_photos": [image_id for image_id,item in config["photos"].items() if item["alignment"].get("issues")],
            "comparison_exceptions": TABLE_OVERHANG,
        },
        "image_quality": {
            "readable_primary_frames": len(images),
            "oriented_dimensions": dict(Counter(f'{item["width"]}x{item["height"]}' for item in images.values())),
            "container_counts": dict(Counter(item["format"] for item in images.values())),
            "exif_orientation_counts": dict(Counter(str(item["exif_orientation"]) for item in images.values())),
            "exact_duplicate_count": len(images) - len({item["sha256"] for item in images.values()}),
        },
        "images": images,
        "split_review": {
            "coverage_verified": True,
            "grouping": "All seats, crop representations, and photos from one session stay in the same split.",
            "generalization_limit": "The collection uses one study area, camera setup, and capture date.",
        },
        "privacy": {
            "raw_photos_included": False,
            "tabletop_detail_filtered": True,
            "crop_exif_removed": True,
            "details": "Uniform block averaging limits fine tabletop detail, which can make very small objects harder to see.",
        },
    }
    # Retain the audit measurements separately from the generated crop checks.
    if audit:
        prepared_notes["source_audit"] = {key: value for key, value in audit.items() if key != "images"}
    write_json(args.bundle / "results" / "dataset_audit.json", prepared_notes)
    print(json.dumps({key: prepared_notes[key] for key in ("photo_count", "sample_count", "pair_count", "crop_count", "split_review")}, indent=2))


if __name__ == "__main__":
    main()
