"""Build private train/validation and test roots without changing the prepared dataset."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile

from seat_manifest import (
    MAIN_CONFIG, STAGE_FIELDS, TEST, TRAIN_VAL, VIEWS, load_protocol, read_manifest, validate_rows,
)


def prepare_stages(prepared, test_labels, output, config):
    if output.exists():
        raise FileExistsError("Use a new, unused stage output directory")
    rows = read_manifest(prepared / "data" / "labels.csv")
    validate_rows(rows, config, TRAIN_VAL | TEST, prepared, require_flags=False)

    # Only the authorized frozen test manifest records the booklet annotations.
    reference = read_manifest(test_labels, (*STAGE_FIELDS, "brown_booklet"))
    validate_rows(reference, config, TEST)
    by_id = {r["sample_id"]: r for r in reference}
    stages = {"train-validation": [], "test": []}
    for row in rows:
        if row["split"] != "test":
            stages["train-validation"].append(row)
            continue
        original = by_id[row["sample_id"]]
        if any(row[k] != original[k] for k in STAGE_FIELDS) or (
            "brown_booklet" in row and row["brown_booklet"] != original["brown_booklet"]
        ):
            raise ValueError(f"Frozen test manifest mismatch for {row['sample_id']}")
        stages["test"].append(original)

    # Do not create either stage until both manifests and all source paths pass.
    output.mkdir(parents=True, exist_ok=False)
    for name, records in stages.items():
        root = output / name
        fields = (*STAGE_FIELDS, "brown_booklet") if name == "test" else STAGE_FIELDS
        for view in VIEWS:
            (root / "data" / "processed" / view).mkdir(parents=True)
        for row in records:
            for view in VIEWS:
                path = row[f"{view}_path"]
                copyfile(prepared / path, root / path)
        with (root / "data" / "labels.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: row[k] for k in fields} for row in records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="Combined prepare_dataset.py bundle")
    parser.add_argument("--test-labels", type=Path, required=True, help="Original frozen test data/labels.csv")
    parser.add_argument("--output", type=Path, required=True, help="New private folder for both stages")
    parser.add_argument("--config", type=Path, default=MAIN_CONFIG)
    args = parser.parse_args()
    prepare_stages(args.prepared, args.test_labels, args.output, load_protocol(args.config))
    print("Created train-validation/ and test/. Run check-train and check-test before use.")


if __name__ == "__main__":
    main()
