"""Train and evaluate the three frozen-protocol SeatSense approaches."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from statistics import mean, median
from time import perf_counter

from run_sensitivity import classification_scores

VIEWS = ("chair_only", "chair_and_table")
MODELS = ("majority", *VIEWS)


def read_rows(root, label_file, permitted):
    with label_file.open(encoding="utf-8-sig", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row["sample_id"])
    if len({r["sample_id"] for r in rows}) != len(rows) or {r["split"] for r in rows} != set(permitted):
        raise ValueError("Unexpected split or duplicate sample")
    counts = Counter(r["split"] for r in rows)
    if counts != permitted:
        raise ValueError(f"Unexpected split counts: {counts}")
    images = defaultdict(set)
    for row in rows:
        sample = row["sample_id"]
        image = row["image_id"]
        seat = row["seat_id"]
        if seat not in ("1","2","3") or sample != f"{image}_seat_{seat}":
            raise ValueError(f"Unexpected sample identity: {sample}")
        if seat in images[image]:
            raise ValueError(f"Duplicate seat in {image}")
        images[image].add(seat)
        for view in VIEWS:
            expected = PurePosixPath("data","processed",view,f"{sample}.jpg")
            if PurePosixPath(row[f"{view}_path"]) != expected or not root.joinpath(*expected.parts).is_file():
                raise ValueError(f"Missing or mismatched {view} crop for {sample}")
    if any(seats != {"1","2","3"} for seats in images.values()):
        raise ValueError("Photo-level count evaluation needs all three seats")
    return rows


def labels_for(rows, classes):
    return [classes.index(row["occupancy_label"]) for row in rows]


def report_scores(truth, pred, classes, rows, *, subset=False):
    scores = classification_scores(truth, pred, classes)
    counts = scores["class_scores"]
    confusion = scores["confusion_matrix"]
    for i, label in enumerate(classes):
        row = counts[label]
        tp = confusion[i][i]
        row["precision"] = tp / row["predicted_count"] if row["predicted_count"] else 0.0
        row["recall"] = tp / row["support"] if row["support"] else None
        if subset and not row["support"]:
            row["f1"] = None
    scores["macro_f1"] = mean(row["f1"] for row in counts.values() if row["f1"] is not None)
    scores["macro_f1_classes"] = [label for label, row in counts.items() if row["f1"] is not None]
    seats = len(truth)
    scores["seats"] = seats
    scores["accuracy"] = sum(a == b for a, b in zip(truth, pred, strict=True)) / seats
    available = classes.index("available")
    unavailable = sum(a != available for a in truth)
    false_available = sum(a != available and b == available for a, b in zip(truth, pred, strict=True))
    scores["false_availability"] = {
        "count": false_available, "unavailable_support": unavailable,
        "rate": false_available / unavailable if unavailable else None,
    }
    if not subset:
        counts_by_photo = defaultdict(lambda: [0, 0])
        for item,a,b in zip(rows,truth,pred,strict=True):
            pair = counts_by_photo[item["image_id"]]
            pair[0] += a == available
            pair[1] += b == available
        scores["available_count_mae"] = mean(abs(a-b) for a,b in counts_by_photo.values())
        scores["photos"] = len(counts_by_photo)
    return scores


def load_image(tf, root, row, view):
    image = tf.io.decode_jpeg(tf.io.read_file(str(root/row[f"{view}_path"])), channels=3)
    if tuple(image.shape) != (224,224,3):
        raise ValueError(f"Unexpected crop dimensions: {row['sample_id']}")
    return image


def setup(seed):
    import numpy as np
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224,224,3), include_top=False, weights="imagenet", pooling="avg",
    )
    base.trainable = False
    return tf, np, base


def features_for(tf, np, base, root, rows, view, batch_size):
    features=[]
    for start in range(0,len(rows),batch_size):
        images=tf.stack([load_image(tf,root,row,view) for row in rows[start:start+batch_size]])
        normalized=tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(images,tf.float32))
        features.append(base(normalized,training=False).numpy())
    return np.concatenate(features)


def make_head(tf, feature_count, class_count):
    return tf.keras.Sequential([
        tf.keras.Input(shape=(feature_count,)),
        tf.keras.layers.Dense(class_count,activation="softmax"),
    ])


def json_write(path, values):
    with path.open("x",encoding="utf-8") as file:
        json.dump(values,file,indent=2,allow_nan=False)
        file.write("\n")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def train(root, rows, config, output):
    seed=config["primary_seed"]
    settings=config["training"]
    classes=config["classes"]
    tf,np,base=setup(seed)
    train_rows=[r for r in rows if r["split"]=="train"]
    val_rows=[r for r in rows if r["split"]=="validation"]
    y_train=np.array(labels_for(train_rows,classes),dtype=np.int64)
    y_val=labels_for(val_rows,classes)
    majority=Counter(y_train.tolist()).most_common(1)[0][0]
    order=np.random.default_rng(seed).permutation(len(train_rows))
    validation={"majority":report_scores(y_val,[majority]*len(y_val),classes,val_rows)}
    weights={}
    for view in VIEWS:
        print(f"Extracting {view} features",flush=True)
        x_train=features_for(tf,np,base,root,train_rows,view,settings["batch_size"])
        x_val=features_for(tf,np,base,root,val_rows,view,settings["batch_size"])
        tf.keras.utils.set_random_seed(seed)
        head=make_head(tf,x_train.shape[1],len(classes))
        head.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=settings["learning_rate"]),
            loss="sparse_categorical_crossentropy",
        )
        callback=tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",patience=settings["patience"],restore_best_weights=True,
        )
        history=head.fit(
            x_train[order],y_train[order],validation_data=(x_val,np.array(y_val,dtype=np.int64)),
            batch_size=settings["batch_size"],epochs=settings["epochs"],shuffle=False,
            verbose=0,callbacks=[callback],
        )
        probabilities=head(x_val,training=False).numpy()
        validation[view]=report_scores(y_val,probabilities.argmax(axis=1).tolist(),classes,val_rows)
        validation[view]["epochs_run"]=len(history.history["loss"])
        kernel,bias=head.get_weights()
        weights[f"{view}_kernel"]=kernel
        weights[f"{view}_bias"]=bias
        print(f"Completed {view}: validation macro F1 {validation[view]['macro_f1']:.6f}",flush=True)
    checkpoint=output/"seatsense_heads.npz"
    with checkpoint.open("xb") as file:
        np.savez_compressed(file,**weights)
    frozen={
        "seed":seed,"tensorflow_version":tf.__version__,"classes":classes,
        "backbone":"MobileNetV2","backbone_weights":"imagenet","pooling":"avg",
        "majority_label":classes[majority],"heads_sha256":fingerprint(checkpoint),
        "training_observations":len(train_rows),"validation_observations":len(val_rows),
        "approaches":validation,"settings":settings,"flagged_pair_in_full_training":True,
        "test_evaluated":False,
    }
    json_write(output/"training_results.json",frozen)
    return frozen


def evaluate(root, rows, config, output, checkpoint_dir):
    frozen=json.loads((checkpoint_dir/"training_results.json").read_text(encoding="utf-8"))
    checkpoint=checkpoint_dir/"seatsense_heads.npz"
    if fingerprint(checkpoint)!=frozen["heads_sha256"] or frozen["settings"]!=config["training"] or frozen["classes"]!=config["classes"] or frozen["seed"]!=config["primary_seed"]:
        raise ValueError("Frozen model or training configuration fingerprint did not match")
    tf,np,base=setup(frozen["seed"])
    classes=frozen["classes"]
    truth=labels_for(rows,classes)
    subset=[i for i,row in enumerate(rows) if row["belongings_location"]=="table_only"]
    subset_rows=[rows[i] for i in subset]
    supports=Counter(row["occupancy_label"] for row in subset_rows)
    brown=sum(row["brown_booklet"]=="1" for row in subset_rows)
    if supports!={"with_belongings":2,"occupied":6} or brown!=3:
        raise ValueError("The test subset differs from the frozen table-only inventory")
    warmup=tf.zeros((1,224,224,3),dtype=tf.float32)
    predictions={"majority":[classes.index(frozen["majority_label"])]*len(rows)}
    latency={}
    with np.load(checkpoint,allow_pickle=False) as weights:
        for view in VIEWS:
            kernel,bias=weights[f"{view}_kernel"],weights[f"{view}_bias"]
            head=make_head(tf,kernel.shape[0],len(classes))
            head.set_weights([kernel,bias])
            def infer(batch):
                normalized=tf.keras.applications.mobilenet_v2.preprocess_input(batch)
                return head(base(normalized,training=False),training=False).numpy()
            for _ in range(3):
                infer(warmup)
            durations,guess=[],[]
            for row in rows:
                photo=tf.cast(tf.expand_dims(load_image(tf,root,row,view),0),tf.float32)
                start=perf_counter()
                probabilities=infer(photo)
                durations.append((perf_counter()-start)*1000)
                guess.append(int(probabilities.argmax(axis=1)[0]))
            predictions[view]=guess
            latency[view]={"median_ms":median(durations),"mean_ms":mean(durations),"observations":len(durations)}
    full={name:report_scores(truth,guess,classes,rows) for name,guess in predictions.items()}
    table_only={name:report_scores([truth[i] for i in subset],[guess[i] for i in subset],classes,subset_rows,subset=True)
                for name,guess in predictions.items()}
    predicted_rows=[{
        "sample_id":row["sample_id"],"occupancy_label":classes[truth[i]],
        "table_only":i in subset,
        **{model:classes[predictions[model][i]] for model in MODELS},
    } for i,row in enumerate(rows)]
    report={
        "scope":"Frozen Session 06, single location and same capture day",
        "seed":frozen["seed"],"heads_sha256":frozen["heads_sha256"],"class_order":classes,
        "tensorflow_version":tf.__version__,"full_test":full,
        "table_only_test":{"counts":dict(supports),"seats":len(subset),"laptops_with_belongings":2,
                           "occupied_brown_booklet":brown,
                           "booklet_novelty":"Project owner identifies this specific booklet as absent from training; object instance identity is not recorded.",
                           "macro_f1_policy":"Average only classes with ground-truth support.","approaches":table_only},
        "inference_time":{
            "devices":[d.device_type for d in tf.config.list_physical_devices() if d.device_type in ("CPU","GPU")],
            "scope":"Single crop preprocessing and forward pass after 3 warm-up calls. Crop decoding and disk IO excluded.",
            "approaches":latency,
        },
        "predictions":predicted_rows,
    }
    json_write(output/"final_evaluation.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("train","test","check-train","check-test"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--checkpoint-dir",type=Path)
    args=parser.parse_args()
    config=json.loads(args.config.read_text(encoding="utf-8"))
    train_phase=args.phase.endswith("train")
    rows=read_rows(args.root,args.root/"data"/"labels.csv",{"train":120,"validation":30} if train_phase else {"test":30})
    if args.phase.startswith("check"):
        print(json.dumps({"checked":len(rows),"phase":args.phase,"split_counts":dict(Counter(r["split"] for r in rows))}))
        return
    args.output.mkdir(parents=True,exist_ok=False)
    summary=(train(args.root,rows,config,args.output) if train_phase
             else evaluate(args.root,rows,config,args.output,args.checkpoint_dir))
    print("SEATSENSE_MAIN_RESULT_JSON",json.dumps(summary,separators=(",",":"),allow_nan=False),flush=True)


if __name__=="__main__":
    main()
