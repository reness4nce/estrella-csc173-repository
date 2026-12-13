"""Validation-only sensitivity check for the approved SeatSense chair-only crops."""

import argparse
from collections import Counter
import csv
import json
from math import sqrt
from pathlib import Path, PurePosixPath
from statistics import mean, variance


def read_inputs(config_path, labels_path, project_root):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    classes = tuple(config["classes"])
    seeds = config["seeds"]
    excluded = set(config["sensitivity_train_exclusion"])
    if len(classes) != 3 or len(set(classes)) != len(classes):
        raise ValueError("Expected three distinct occupancy classes")
    if len(seeds) < 3 or len(seeds) != len(set(seeds)) or not all(type(seed) is int and seed >= 0 for seed in seeds):
        raise ValueError("Expected at least three distinct non-negative seeds")
    if excluded != {"S02_IMG008_seat_2"}:
        raise ValueError("Only the approved training-only sensitivity exclusion is allowed")

    with labels_path.open(encoding="utf-8-sig", newline="") as file:
        selected = [row for row in csv.DictReader(file) if row["split"] in ("train", "validation")]
    samples = {row["sample_id"]: row for row in selected}
    if len(samples) != len(selected):
        raise ValueError("Duplicate sample identifier in the training or validation labels")
    training = sorted((row for row in selected if row["split"] == "train"), key=lambda row: row["sample_id"])
    validation = sorted((row for row in selected if row["split"] == "validation"), key=lambda row: row["sample_id"])
    if len(training) != config["expected_counts"]["train"] or len(validation) != config["expected_counts"]["validation"]:
        raise ValueError("The received training or validation count differs from the frozen protocol")
    for sample_id in excluded:
        if sample_id not in samples or samples[sample_id]["split"] != "train":
            raise ValueError("The sensitivity exclusion does not identify a training row")
        if samples[sample_id]["occupancy_label"] != "with_belongings":
            raise ValueError("The flagged training row no longer has its frozen occupancy label")

    for row in selected:
        identifier_path = PurePosixPath("data", "processed", "chair_only", f"{row['sample_id']}.jpg")
        if row["occupancy_label"] not in classes or PurePosixPath(row["chair_only_path"]) != identifier_path:
            raise ValueError(f"Unexpected class or crop path for {row['sample_id']}")
        if not project_root.joinpath(*identifier_path.parts).is_file():
            raise FileNotFoundError(str(identifier_path))
    return config, training, validation


def classification_scores(truth, prediction, classes):
    if len(truth) != len(prediction) or not len(truth):
        raise ValueError("Prediction and reference counts differ or are empty")
    confusion = [[0] * len(classes) for _ in classes]
    for actual, predicted in zip(truth, prediction, strict=True):
        confusion[int(actual)][int(predicted)] += 1

    scores = {}
    for i, label in enumerate(classes):
        support = sum(confusion[i])
        predicted_count = sum(row[i] for row in confusion)
        denominator = support + predicted_count
        scores[label] = {
            "f1": 2 * confusion[i][i] / denominator if denominator else 0.0,
            "support": support,
            "predicted_count": predicted_count,
        }
    return {
        "macro_f1": mean(item["f1"] for item in scores.values()),
        "class_scores": scores,
        "confusion_matrix": confusion,
    }


def summarize(runs):
    kept = [run["kept"]["macro_f1"] for run in runs]
    excluded = [run["excluded"]["macro_f1"] for run in runs]
    paired = [a - b for a, b in zip(kept, excluded, strict=True)]
    spread = sqrt((variance(kept) + variance(excluded)) / 2)
    gap = mean(paired)
    return {
        "kept_mean_macro_f1": mean(kept),
        "excluded_mean_macro_f1": mean(excluded),
        "mean_paired_gap_kept_minus_excluded": gap,
        "pooled_within_condition_sample_sd": spread,
        "immaterial_under_prespecified_rule": abs(gap) <= spread,
    }


def extract_features(tf, np, backbone, root, rows, batch_size):
    features = []
    for start in range(0, len(rows), batch_size):
        photos = []
        for row in rows[start:start + batch_size]:
            payload = tf.io.read_file(str(root / row["chair_only_path"]))
            photo = tf.io.decode_jpeg(payload, channels=3)
            if tuple(photo.shape) != (224, 224, 3):
                raise ValueError(f"Unexpected dimensions for {row['sample_id']}")
            photos.append(photo)
        images = tf.cast(tf.stack(photos), tf.float32)
        normalized = tf.keras.applications.mobilenet_v2.preprocess_input(images)
        features.append(backbone(normalized, training=False).numpy())
    return np.concatenate(features)


def train_once(tf, seed, settings, x_train, y_train, x_val, y_val, classes):
    tf.keras.utils.set_random_seed(seed)
    head = tf.keras.Sequential([
        tf.keras.Input(shape=(x_train.shape[1],)),
        tf.keras.layers.Dense(len(classes), activation="softmax"),
    ])
    head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=settings["learning_rate"]),
        loss="sparse_categorical_crossentropy",
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=settings["patience"], restore_best_weights=True,
    )
    history = head.fit(
        x_train, y_train, validation_data=(x_val, y_val), epochs=settings["epochs"],
        batch_size=settings["batch_size"], shuffle=False, verbose=0, callbacks=[early_stop],
    )
    probabilities = head(x_val, training=False).numpy()
    return {
        **classification_scores(y_val, probabilities.argmax(axis=1), classes),
        "training_observations": len(y_train),
        "epochs_run": len(history.history["loss"]),
    }


def run_training(config, training, validation, root, weights):
    import numpy as np
    import tensorflow as tf

    settings = config["training"]
    classes = tuple(config["classes"])
    class_index = {label: i for i, label in enumerate(classes)}
    exclusion = set(config["sensitivity_train_exclusion"])
    tf.keras.utils.set_random_seed(config["seeds"][0])
    tf.config.experimental.enable_op_determinism()
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights=weights, pooling="avg",
    )
    backbone.trainable = False
    x_train = extract_features(tf, np, backbone, root, training, settings["batch_size"])
    x_val = extract_features(tf, np, backbone, root, validation, settings["batch_size"])
    y_train = np.array([class_index[row["occupancy_label"]] for row in training], dtype=np.int64)
    y_val = np.array([class_index[row["occupancy_label"]] for row in validation], dtype=np.int64)

    runs = []
    for seed in config["seeds"]:
        order = np.random.default_rng(seed).permutation(len(training))
        pruned = np.array([i for i in order if training[i]["sample_id"] not in exclusion])
        comparisons = {}
        for name, selection in (("kept", order), ("excluded", pruned)):
            scores = train_once(tf, seed, settings, x_train[selection], y_train[selection], x_val, y_val, classes)
            comparisons[name] = scores
            print(f"Seed {seed} {name}: validation macro F1 {scores['macro_f1']:.6f}", flush=True)
        runs.append({"seed": seed, **comparisons})
    return {
        "dataset": "SeatSense",
        "representation": "chair_only",
        "protocol": config,
        "tensorflow_version": tf.__version__,
        "feature_extractor_weights": "imagenet",
        "validation_class_supports": dict(Counter(row["occupancy_label"] for row in validation)),
        "runs": runs,
        "comparison": summarize(runs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/training_sensitivity.json"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/sensitivity_results.json"))
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    config, training, validation = read_inputs(args.config, args.labels, args.project_root)
    if args.check_inputs:
        print(json.dumps({
            "training_count": len(training),
            "validation_count": len(validation),
            "seeds": config["seeds"],
            "sensitivity_train_exclusion": config["sensitivity_train_exclusion"],
        }))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run_training(config, training, validation, args.project_root, "imagenet")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result["comparison"], indent=2))


if __name__ == "__main__":
    main()
