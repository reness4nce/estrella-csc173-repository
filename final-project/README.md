# Seat Occupancy Classification in University Study Spaces: Comparing Chair-Only and Chair-and-Table Views Using MobileNetV2 (SeatSense)

**CSC173 Intelligent Systems — Individual Final Project**  
*Mindanao State University – Iligan Institute of Technology (MSU-IIT)*  
**Student:** Rene Jr. C. Estrella, 2023-3418  
**Semester:** First Semester, AY 2026–2027  
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org) [![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange)](https://www.tensorflow.org/)

## Abstract

An empty chair at a university study table may still be unavailable when someone leaves a laptop or other belongings on its assigned tabletop. SeatSense estimates availability for three seats from a fixed-camera image at one MSU-IIT study table. The dataset contains 60 staged photos and 180 labeled seat instances collected in six sessions on one day. Each seat has a chair-only crop and a paired chair-and-table crop. Both models used a frozen ImageNet-pretrained MobileNetV2 backbone and a trained three-class head to predict available, occupied, or with belongings. The experiment held training settings constant across the two views and included a majority-class baseline.

On the held-out session, adding the tabletop reduced false availability from 9.1% (2 of 22 unavailable seats) to 0% (0 of 22), increased macro F1 from 0.7475 to 0.8788, and reduced availability count error from 0.2 to 0.0 seats per photo. Both false-availability errors involved unattended laptops. The project contributes a paired comparison of the two crop views, an analysis of seat-level errors, a Gradio comparison notebook, and a local authenticated gallery implementation for authorized datasets. Evaluation covered one table, one camera position, and one capture day.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction

### Problem Statement

Students looking for a place to study at MSU-IIT may find an empty chair whose assigned space is held by belongings. A chair-only crop can miss the laptop or bag on the tabletop. SeatSense classifies the visible state of each of three seats and counts those that appear available at the time of the photo.

### Objectives

- Compare matched MobileNetV2 classifiers trained on chair-only and chair-and-table crops against a majority-class baseline.
- Measure false availability as the primary outcome and use `0.80` macro F1 as the chair-and-table target on the held-out session.
- Demonstrate the seat labels and estimated available-seat count for both models from the same photo.

![Annotated training example showing the three chairs and their assigned tabletop regions](docs/SeatSense-demo-preview.jpg)

The [proposal](proposal.md) describes the original experiment. The [progress report](progress.md) records development through Session 05 validation. Watch the [presentation](https://youtu.be/F59llCDzW-U) or the [live demo](https://docs.google.com/videos/d/1rl7nqD6atDwlt-GV3BGWM6zspHLR-clpJNc1zCEFc2M/play?usp=sharing). The [presentation page](presentation-link.md) also links to the slides.

## Related Work

Huy et al. [4] used capacitance and infrared sensors at shared tables to distinguish a clear seat, a seated person, and an empty chair with objects on its tabletop. The SeatU library project [5] evaluated both the three seat labels and the simpler question of whether a seat was free. In SeatSense, confusing a person with belongings changes the three-class label, but either prediction still tells a student the seat is unavailable.

SeatSense tests whether including the assigned tabletop helps a camera-based classifier recognize these states. Both views use MobileNetV2 [1] with ImageNet weights [2] and the same Keras implementation [3]. Keeping the labels, split, and training settings fixed makes it possible to compare the two views on the same seats.

Two parking occupancy studies illustrate how the evaluation setup affects what can be concluded. The PKLot study [6] kept images from the same day together to reduce the chance of the same parked car appearing in both training and testing. Amato et al. [7] classified individual parking spaces in CNRPark-EXT using images from nine camera viewpoints. SeatSense groups photos by session, but all six sessions share one day and one camera position. The held-out session therefore leaves performance on a different day or from a new angle untested.

## Methodology

### Dataset

The dataset contains 60 staged photos of the same three seats across six sessions, with 10 photos per session. Each seat has two crops at `224 × 224` pixels. Both crops of a seat, all seats from the same photo, and all photos from a session stay in the same split.

| Split | Capture sessions | Photos | Labeled seats |
|---|---|---:|---:|
| Training | Sessions 01–04 | 40 | 120 |
| Validation | Session 05 | 10 | 30 |
| Held-out test | Session 06 | 10 | 30 |

- **Available.** The chair is empty and the assigned seat area is clear.
- **Occupied.** A person is seated, with or without belongings.
- **With belongings.** The chair is empty and belongings are visible on the chair, assigned tabletop, or both.

Because the camera and seats stay in place, each chair can be paired with a predefined tabletop region after alignment. The pipeline copies the masked chair view and adds only the assigned tabletop. Before resizing, it checks that the two views match outside that region. Both crops use the same boundaries and padding to preserve aspect ratio. Training used no augmentation.

The same 14-pixel block averaging rule applies to every tabletop regardless of the seat label. This reduces visible detail without making the presence of the filter a clue to the class. It can also make a small item harder to distinguish from the table surface.

![SeatSense dataset distribution by split and seat label](images/dataset_distribution.png)

### Architecture

- **Baseline A (Majority).** Always predicts the most common training label (`available`).
- **Baseline B (Chair-only).** Uses the chair region.
- **Approach C (Chair-and-table).** Uses the chair and its assigned tabletop. Both learned models use the same feature extractor and head architecture.

![SeatSense architecture from paired seat crops through preprocessing, frozen MobileNetV2, global average pooling, and a three-class head to seat labels and the available-seat count](images/seatsense-architecture.png)

| Parameter | Value |
|---|---|
| Backbone | ImageNet-pretrained MobileNetV2, frozen |
| Input | `224 × 224 × 3` |
| Trainable head | Three-class dense layer with softmax |
| Batch size | 16 |
| Learning rate | 0.001 |
| Maximum epochs | 20 |
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Early stopping | Validation loss, patience 4, restore best weights |
| Main seed | 173 |
| Augmentation | None |

With 120 training seats, I kept MobileNetV2 frozen to limit the number of trainable weights and reduce the risk of overfitting [8]. Global average pooling produces 1,280 features per crop. Each head learns three weights per feature and one bias per class, for **3,843 trainable parameters** (`1,280 × 3 + 3`). The trade-off is that the backbone cannot adapt its features to small tabletop items.

Both heads used the same deterministic batch order. The frozen checkpoints were evaluated on Session 06 after training settings were fixed.

### Training Code Snippet

The following excerpt trains one classification head using precomputed MobileNetV2 features. The [main experiment script](src/run_main_experiment.py) implements both views.

```python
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
```

## Experiments & Results

### Metrics

False availability is the proportion of truly unavailable seats predicted as `available`. Available-count mean absolute error (MAE) is the average absolute difference between predicted and actual available-seat counts per photo. Macro F1 weights the three seat labels equally.

#### Session 05 Validation

Results below are recorded in [models/training_results.json](models/training_results.json) (seed 173, 30 validation seats across 10 photos, and 21 unavailable seats). See [progress.md](progress.md) for per-class precision/recall/F1, confusion matrices, the 3-seed sensitivity check, and the full experiment log.

| Approach | Epochs Run | False Availability Rate ↓ (Primary) | Available-Count MAE ↓ | Macro F1 ↑ (Target ≥ 0.80) | Accuracy ↑ |
|---|---:|---:|---:|---:|---:|
| **Baseline A:** Majority (`available`) | — | 100.0% (21/21) | 2.1 | 0.1538 | 30.0% (9/30) |
| **Baseline B:** Chair-Only (`MobileNetV2`) | 14 | 23.8% (5/21) | 0.5 | **0.8144** | 80.0% (24/30) |
| **Approach C:** Chair-and-Table (`MobileNetV2`) | 20 | **19.0% (4/21)** | **0.4** | 0.8084 | 80.0% (24/30) |

![Session 05 validation metrics and confusion matrices](images/validation_results.png)

#### Session 06 Held-Out Results

Session 06 contains 30 seats across 10 photos. Eight are `available`, 18 are `occupied`, and four are `with_belongings`. The false availability denominator is the 22 occupied or belongings-held seats. Aggregate results are published in [results/final_evaluation_public.json](results/final_evaluation_public.json).

| Approach | False availability (primary) | Available-count MAE (seats/photo) | Macro F1 | Accuracy |
| --- | --- | --- | --- | --- |
| Majority | 100.0% (22/22) | 2.2 | 0.1404 | 26.7% (8/30) |
| Chair-only | 9.1% (2/22) | 0.2 | 0.7475 | 83.3% (25/30) |
| Chair-and-table | **0.0% (0/22)** | **0.0** | **0.8788** | **90.0% (27/30)** |

The chair-and-table model reached the proposal’s **0.80 macro F1 target** on the held-out session.

#### Per-class scores (precision / recall / F1)

| True class (support) | Majority | Chair-only | Chair-and-table |
| --- | --- | --- | --- |
| available (8) | 0.267 / 1.000 / 0.421 | 0.800 / 1.000 / 0.889 | 1.000 / 1.000 / 1.000 |
| occupied (18) | 0.000 / 0.000 / 0.000 | 1.000 / 0.833 / 0.909 | 1.000 / 0.833 / 0.909 |
| with_belongings (4) | 0.000 / 0.000 / 0.000 | 0.400 / 0.500 / 0.444 | 0.571 / 1.000 / 0.727 |

#### Confusion counts

Each cell lists predictions in the order `available`, `occupied`, `with_belongings`.

| True class (support) | Majority | Chair-only | Chair-and-table |
| --- | --- | --- | --- |
| available (8) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 |
| occupied (18) | 18 / 0 / 0 | 0 / 15 / 3 | 0 / 15 / 3 |
| with_belongings (4) | 4 / 0 / 0 | 2 / 0 / 2 | 0 / 0 / 4 |

#### Inference Timing

Median CPU inference was **251.7 ms** for chair-only and **249.4 ms** for chair-and-table. Each median uses 30 single-crop measurements after three warm-up calls. The timed step was input preprocessing and the model forward pass for an already decoded crop.

### Demo

#### Gradio comparison

Open the [SeatSense notebook](notebooks/05_seatsense_demo.ipynb) to explore two views of the same three seats.

**Held-Out Test Examples** opens on **Photo 05** with a masked crop of the right seat and its pixelated tabletop. Select **01–10** to compare the annotations with both models’ saved Session 06 predictions. The other nine examples show labels only. Switching examples runs no inference. The original test records contain no confidence scores.

![Photo 05 in Gradio. Seat 3 has an empty chair and a laptop on the pixelated tabletop. The chair-only model reports one available seat and the chair-and-table model reports zero.](docs/SeatSense-gradio-comparison.png)

In **Photo 05**, all three seats were in use. The chair at seat 3 was empty, but a laptop was on the table. The chair-only model marked the seat available. The chair-and-table model correctly reported **With belongings**. Blue rows show where the models disagree. **False available** marks an unavailable seat predicted free. **Label mismatch** marks any other incorrect prediction. Try **Photo 10** to see how both models can agree and still get a seat wrong.

**Upload Your Own Photo** checks alignment and runs both frozen models on a new JPEG or PNG. Use a 4:3 landscape photo of the same table from the original camera position, at least 560 × 420 pixels and up to 30 MB. Each panel shows a filtered preview, seat labels, confidence scores and an available-seat count. Expand **Show model inputs** to inspect the labeled crops. **Clear** removes the displayed results. Uploads do not change the saved evaluation.

**Run the demo**

1. For local use, install `requirements-gallery.txt` in a Python 3.12 notebook environment. Run **Verify saved Session 06 labels** and **Build the two-tab SeatSense demo**.
2. Run **Open the password-protected Gradio demo**. Leave sharing off locally. In Colab, enable `ENABLE_COLAB_SHARE` only if you need a temporary link. Choose a temporary password and sign in as `seatsense`. Keep the password and link private.
3. When finished, set `STOP_DEMO` to true and run the last cell.

Only upload photos you have permission to process. The original goes to the Python runtime. Use a local runtime for private images. Colab processes uploads remotely. Keep Session 06 photos and edited copies out of the upload tab.

#### Local Private Gallery Implementation (`src/private_gallery.py`)

This repository also includes the source code for the local authenticated Gradio gallery ([src/private_gallery.py](src/private_gallery.py) and `src/gallery_ui.{html,css,js}`) used for private offline review of the full 60-photo dataset and Session 06 playback. **The full gallery, raw photographs, full crop dataset and unredacted evaluation records remain private.**

Running the gallery requires an **authorized local copy** of the private dataset (`data/`), dataset audit (`results/dataset_audit.json`), and original evaluation record (`results/final_evaluation.json`), together with the gallery dependencies in [requirements-gallery.txt](requirements-gallery.txt):

```bash
python -m pip install -r requirements-gallery.txt
python -B src/private_gallery.py
# Or restrict the viewer to saved Session 06 predictions and hash-verified crops:
python -B src/private_gallery.py --playback
```

By design, `src/private_gallery.py` binds only to `127.0.0.1` with public sharing and analytics disabled, requires a per-session password (`seatsense`), refuses to run in Colab or hosted Spaces runtimes, strips EXIF metadata, masks the surrounding room, and blocks live inference on Session 06 so held-out playback reads only frozen saved predictions. Synthetic unit tests in [tests/test_gallery.py](tests/test_gallery.py) verify these privacy and evaluation boundaries without requiring private photographs.

## Discussion

### Error Analysis

**Pre-training crop check.** Two strap tips from a backpack on the table appeared in one chair-only training crop. Across three matched seeds, mean Session 05 macro F1 for chair-only was 0.8024 with that crop and 0.8144 without it ([results/sensitivity_results_public.json](results/sensitivity_results_public.json)). The gap (0.0120) was smaller than the pooled standard deviation across seeds (0.0147), so the [prespecified rule](configs/training_sensitivity.json) supported keeping all 120 training seats. This descriptive check cannot establish equivalence.

**Prespecified table-only subset.** The [pre-training notes](results/pre_training_notes_public.txt) called for a separate report on all eight seats with items only on the tabletop. Both models correctly labeled the six occupied seats. The other two chairs were empty, one with an open laptop on its assigned tabletop and one with a closed laptop. Chair-only labeled both `available`. Chair-and-table correctly labeled both `with_belongings`. With no true `available` seats, macro F1 for this subset averages only the two represented classes (0.5000 for chair-only and 1.0000 for chair-and-table).

#### Post hoc analysis

The saved Session 06 predictions show how often each model was right on the same seat.

| Paired outcome | Seats |
| --- | ---: |
| Both correct | 23 |
| Only chair-only correct | 2 |
| Only chair-and-table correct | 4 |
| Both incorrect | 1 |

Each model mislabeled three occupied seats as `with_belongings`, but only one error was shared. The wider view corrected two occupied-seat errors and introduced two others. These mistakes still counted the seats as unavailable. The two laptops accounted for the net gain of two correct predictions and the drop in false availability from 2/22 to 0/22.

**Sensitivity check.** After reviewing the test results, I excluded only the two unattended laptop cases in memory and rescored the saved predictions. The original 30-seat evaluation remains primary.

| Model | Correct | Accuracy | Three-class macro F1 | False available / unavailable |
| --- | ---: | ---: | ---: | ---: |
| Chair-only | 25/28 | 89.3% | 0.8268 | 0/20 |
| Chair-and-table | 25/28 | 89.3% | 0.8268 | 0/20 |

**Validation versus test.** Session 05 had 9 available, 8 occupied and 13 belongings-held seats, compared with 8, 18 and 4 in Session 06. Both models got 24/30 right on validation. Chair-only’s higher occupied F1 (0.9333 vs. 0.8571) narrowly outweighed its lower F1 on the other two classes, giving it a small macro F1 lead (0.8144 vs. 0.8084). On test, occupied F1 tied at 0.9091. The two laptops made up half of the belongings class, so missing both lowered chair-only’s belongings recall to 2/4 and also reduced its precision for `available`. The different mix of examples may help explain the reversal, but two small sessions cannot establish its cause.

### Limitations

With 30 test seats, changing one prediction from wrong to right shifts accuracy by about 3.33 percentage points. The three seats in each photo share lighting and camera geometry, so they are not fully independent. All six sessions used one table on one day, and people or belongings could recur. The two unattended laptops provide little evidence about smaller items or objects near seat boundaries. The saved crops depend on the configured camera position.

## Ethical Considerations

- **Consent.** Volunteers consented to having their photos taken for this project. The 60-photo dataset and full gallery remain private. Before projecting, recording, or sharing any dataset image, permission for that specific audience is confirmed and images are checked for readable screens, documents, or identifying details.
- **Privacy.** Previews and crops mask the surrounding scene, apply 14-pixel block averaging to obscure tabletop details, and omit EXIF metadata. The only Session 06 image approved for the public notebook and README screenshot is the filtered crop of Photo 05, seat 3. The separate training preview is also filtered. Raw photos, other test crops, dataset audits and unredacted evaluation records stay private.
- **Representativeness.** The staged dataset represents one table and limited variation in people, belongings, and lighting. Accuracy at other locations or on a different capture day remains unmeasured.
- **Consequences of errors.** A false `available` prediction could send a student to a seat already in use. If the system marks a free seat as unavailable, a student might pass it up. Students should check the space in person. A `with_belongings` label does not give anyone permission to move another person’s property.
- **Responsible use.** SeatSense estimates visible availability at the time of the photo. It cannot determine who owns an item or how long a seat has been unattended. Tracking individuals would turn the system into a surveillance tool. Any use beyond the prototype would require authorization for the location and image use.
- **AI-use disclosure.** I collected and labeled the data, ran the original model experiments, and guided the analysis. ChatGPT and coding assistants helped me brainstorm the proposal, review related work, write documentation, and prepare public summaries. They also helped organize the dataset preparation steps, implement input checks and regression tests, and build the Gradio comparison and private gallery. They helped me verify metrics and analyze paired errors using saved predictions. This included the post hoc check of how the scores changed when I left out the two unattended laptop cases.

## Conclusion

On Session 06, the chair-and-table model met the macro F1 target and matched the available-seat count in all 10 photos. Its advantage in detecting unavailable seats came from the two unattended laptops. Both models correctly identified 15 of 18 occupied seats. Testing more tabletop items on separate days and at different tables and camera angles would show how well this result holds beyond the original setup.

## Installation

Clone the coursework repository and enter the project directory.

```bash
git clone https://github.com/reness4nce/estrella-csc173-repository.git
cd estrella-csc173-repository/final-project
```

The shared CLI scripts in `src/` were inspected with **Python 3.12** and trained using **TensorFlow 2.21.0**.

### Create a Virtual Environment and Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs:
- `tensorflow==2.21.0` — frozen ImageNet `MobileNetV2` feature extraction and 3-class head training (`tf.keras`)
- `numpy` — deterministic batch ordering and `.npz` checkpoint storage
- `Pillow` — EXIF orientation, ROI masking, tabletop block averaging, and crop generation

For the public Gradio notebook or the separate private gallery, run `pip install -r requirements-gallery.txt`. Only the private gallery requires the local dataset.

*Note: Running training or sensitivity fits requires access to the public ImageNet `MobileNetV2` weights cached or downloaded by `tf.keras` on first use. Input validation checks (`check-train`, `check-test`, `--check-inputs`) run without importing TensorFlow.*

The trained heads are in [models/seatsense_heads.npz](models/seatsense_heads.npz). Keras loads the ImageNet backbone from its cache or downloads it on first use.

### Check the saved results without photos

The [public evaluation record](results/final_evaluation_public.json) separates the primary 30-seat test (`full_test`), the eight prespecified table-only seats (`table_only_test`), and the supplementary comparisons (`post_hoc_analysis`). It also includes Session 05 validation scores and CPU timing. The [pre-training notes](results/pre_training_notes_public.txt) describe the backpack strap check and the planned test analysis. The [three-seed sensitivity results](results/sensitivity_results_public.json) report the strap check on validation data.

Run this Python example from `final-project/` to verify the saved model file and recalculate the full-test scores. Matrix rows are true labels and columns are predictions, both in the order `available`, `occupied`, `with_belongings`. The first column below the diagonal counts unavailable seats predicted as available.

```python
import hashlib, json
from pathlib import Path

report = json.loads(Path("results/final_evaluation_public.json").read_text(encoding="utf-8"))
weights = Path("models/seatsense_heads.npz").read_bytes()
assert hashlib.sha256(weights).hexdigest() == report["heads_sha256"]

for model, scores in report["full_test"].items():
    cm = scores["confusion_matrix"]
    total = sum(map(sum, cm))
    correct = sum(row[i] for i, row in enumerate(cm))
    f1 = []
    for i, row in enumerate(cm):
        predicted = sum(r[i] for r in cm)
        f1.append(2 * row[i] / (sum(row) + predicted))
    false_available = sum(row[0] for row in cm[1:])
    unavailable = sum(map(sum, cm[1:]))
    print(model, f"{correct}/{total} correct, macro F1 {sum(f1)/len(f1):.4f}, "
                 f"{false_available}/{unavailable} false available")
```

The public evaluation JSON contains aggregate counts. The [demo notebook](notebooks/05_seatsense_demo.ipynb) also shows the ground truth and saved predictions for each test seat. Reproducing inference on the original images requires authorized access to the private dataset.

### Run the automated tests without photos

From `final-project/`, run:

```bash
python -B -m unittest discover -s tests -v
```

- `tests/test_manifests.py` tests the split, label, crop-path, and stage round-trip validators using synthetic data and the Python standard library only.
- `tests/test_gallery.py` tests gallery privacy masking, EXIF removal, and test-split inference boundaries using synthetic images (requires `Pillow` from `requirements.txt`).
- `tests/test_playback.py` checks private Session 06 playback consistency and automatically skips when the private dataset and unredacted evaluation files are absent.

### Reproduce the Experiments

Use the project scripts with two separate private dataset roots. Each root contains `data/labels.csv` and the matching JPEGs under `data/processed/chair_only/` and `data/processed/chair_and_table/`. If you have the original authorized stage archives, extract each into its own private directory and use the directory containing `data/` as its root. To build both roots from the combined crop bundle, follow step 4 first.

| Root used below | Sessions | Seats | Paired crop files |
| --- | --- | ---: | ---: |
| `train-validation/` | 01–04 training and 05 validation | 120 + 30 | 300 |
| `test/` | 06 held out | 30 | 60 |

Run these commands from `final-project/`. Replace the example paths with authorized private locations. Use fresh output directories for staging, training, and evaluation. Both `check-*` commands accept `--output` for CLI compatibility and write no files.

#### 1. Verify the train/validation input bundle (`check-train`)

Both checks validate the configured split for every image, all three seat IDs per photo, the occupancy and belongings labels, and the paths and presence of both crops. The original stage manifests omit `session_id`, so the checks derive it from `image_id` and check it against `session_id` whenever that column is present. For example, changing a Session 05 row’s split to `test` fails even when the row count is correct.

```bash
python src/run_main_experiment.py check-train \
  --root /path/to/scratch/stages/train-validation \
  --config configs/training_main.json \
  --output /path/to/unused-check-dir
```

Expected verification output (confirmed against the authorized train/validation bundle):
```json
{"checked": 150, "phase": "check-train", "split_counts": {"train": 120, "validation": 30}}
```

#### 2. Reproduce main training & Session 05 validation (`train`)

Trains both `chair_only` and `chair_and_table` classification heads on the `120` training seats using the frozen `MobileNetV2` backbone, evaluates both views plus the majority baseline on the `30` Session 05 validation seats, and writes a fresh `seatsense_heads.npz` and `training_results.json`:

```bash
python src/run_main_experiment.py train \
  --root /path/to/scratch/stages/train-validation \
  --config configs/training_main.json \
  --output /path/to/scratch/train-replay
```

#### 3. Verify & reproduce the pre-training sensitivity check (`run_sensitivity.py`)

Runs the validation-only 3-seed check (`seeds = 173, 344, 899`) comparing keeping all `120` training seats vs. excluding `S02_IMG008_seat_2` (`119` seats) on `chair_only` crops:

```bash
# Lightweight input verification (no TensorFlow import)
python src/run_sensitivity.py \
  --project-root /path/to/scratch/stages/train-validation \
  --config configs/training_sensitivity.json \
  --labels /path/to/scratch/stages/train-validation/data/labels.csv \
  --check-inputs

# Full 3-seed validation sensitivity run
python src/run_sensitivity.py \
  --project-root /path/to/scratch/stages/train-validation \
  --config configs/training_sensitivity.json \
  --labels /path/to/scratch/stages/train-validation/data/labels.csv \
  --output /path/to/scratch/sensitivity-replay.json
```

#### 4. Prepare separate dataset roots from the combined bundle

If you already have the combined bundle, skip the first command. Otherwise, rebuild it from authorized raw photos and the verified photo-level CSV.

```bash
python src/prepare_dataset.py \
  --source-project /path/to/authorized-raw-project \
  --collection /path/to/authorized-raw-project/data/collection_verified.csv \
  --config configs/roi_config.json \
  --bundle /path/to/scratch/prepared-dataset
```

The combined bundle contains all 180 seats. Use the original, authorized Session 06 `data/labels.csv` as the source of the `brown_booklet` flags. The crop builder does not record these flags. If the test manifest is unavailable, the combined CSV alone cannot reproduce the frozen test stage.

```bash
python src/prepare_stages.py \
  --prepared /path/to/scratch/prepared-dataset \
  --test-labels /path/to/authorized-session-06-stage/data/labels.csv \
  --config configs/training_main.json \
  --output /path/to/scratch/stages
```

The command validates the combined manifest, matches the reference rows by `sample_id`, and checks the shared fields before copying any crops. It writes only the stage columns and the corresponding JPEGs into `stages/train-validation/` and `stages/test/`. Keep both directories private. Run `check-train` and `check-test` on the respective roots before use.

#### 5. Reproduce the frozen Session 06 test

The test manifest must include `belongings_location` and a binary `brown_booklet` value (`0` or `1`) on every row. The frozen inventory has six occupied and two unattended table-only seats. Three of those occupied seats have the booklet flag. The check verifies these counts and flag placement without loading a model. It cannot authenticate the underlying annotations or the image contents.

For input verification, run only the first command. The optional `test` command performs inference with the saved heads and requires a new output directory.

```bash
python src/run_main_experiment.py check-test \
  --root /path/to/scratch/stages/test \
  --config configs/training_main.json \
  --output /path/to/unused-check-dir

python src/run_main_experiment.py test \
  --root /path/to/scratch/stages/test \
  --config configs/training_main.json \
  --checkpoint-dir models \
  --output /path/to/scratch/session-06-replay
```

### Repository Structure

```text
final-project/
├── .gitignore                           # Excludes private data, recordings, local launchers, and caches
├── proposal.md                          # Project proposal and research design
├── progress.md                          # Validation-stage progress report & experiment log
├── README.md                            # Final report, public verification, and reproduction commands
├── presentation-link.md                 # Presentation, live demo and slides
├── requirements.txt                     # Shared CLI script dependencies
├── requirements-gallery.txt             # Gradio dependencies for the demo and private gallery
├── src/
│   ├── prepare_dataset.py               # Alignment, privacy filtering, and paired 224×224 crop builder
│   ├── seat_manifest.py                 # Shared session, label, crop path, and metadata checks
│   ├── prepare_stages.py                # Create separate private train/validation and test roots
│   ├── run_sensitivity.py               # 3-seed validation-only sensitivity check (chair_only)
│   ├── run_main_experiment.py           # Main train/validation (and frozen test) CLI entry point
│   ├── private_gallery.py               # Authenticated local viewer (requires authorized local data)
│   └── gallery_ui.{html,css,js}         # Gallery controls, comparison panels, and input previews
├── tests/
│   ├── test_gallery.py                  # Synthetic gallery privacy and prediction boundary tests
│   ├── test_manifests.py                # Synthetic input checks and stage round-trip tests
│   └── test_playback.py                 # Session 06 playback consistency checks (private data only)
├── configs/
│   ├── roi_config.json                  # 1120×840 canvas, chair polygons, and per-photo tabletop alignment
│   ├── training_sensitivity.json        # Matched seeds (173, 344, 899) and sensitivity exclusion
│   └── training_main.json               # Main seed (173), hyperparameters, and session split protocol
├── models/
│   ├── seatsense_heads.npz              # Trained 3-class softmax head weights (chair_only & chair_and_table)
│   └── training_results.json            # Session 05 validation metrics & checkpoint fingerprint (test_evaluated: false)
├── notebooks/
│   └── 05_seatsense_demo.ipynb          # Saved results, Photo 05 preview and live uploads
├── results/
│   ├── pre_training_notes.txt           # Validation-stage strap review and sensitivity protocol
│   ├── pre_training_notes_public.txt    # Public crop review, sensitivity check, and test protocol summary
│   ├── sensitivity_results_public.json  # Three paired validation runs with and without the flagged crop
│   └── final_evaluation_public.json     # Frozen test, table-only subset, timing, and post hoc summaries
├── images/
│   ├── dataset_distribution.png         # Session-grouped dataset split and class distribution
│   ├── seatsense-architecture.png       # SeatSense inference pipeline diagram
│   └── validation_results.png           # Session 05 validation metrics and confusion matrices
└── docs/
    ├── SeatSense-demo-preview.jpg       # Privacy-filtered study-region & demo preview (training example)
    └── SeatSense-gradio-comparison.png  # Gradio comparison with the Photo 05 seat 3 crop
```

## References

1. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR. [Paper](https://arxiv.org/abs/1801.04381)
2. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR. [Paper](https://doi.org/10.1109/CVPR.2009.5206848)
3. TensorFlow. *tf.keras.applications.MobileNetV2.* [Keras API documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2)
4. Huy, N. H. H., Gulati, N., Lee, Y., & Balan, R. K. (2015). *Real-time detection of seat occupancy and hogging.* IoT-App, 29–34. [Paper](https://doi.org/10.1145/2820975.2820981)
5. Lin, H., Shao, H., Lou, J., & Huang, J. (2021). *SeatU: Sensing System for Real-time Library Seat Availability Detection.* ECE 445 senior design report. [Report](https://courses.grainger.illinois.edu/ece445zjui/getfile.asp?id=19454)
6. de Almeida, P. R. L., Oliveira, L. S., Britto Jr., A. S., Silva Jr., E. J., & Koerich, A. L. (2015). *PKLot – A robust dataset for parking lot classification.* Expert Systems with Applications, 42(11), 4937–4949. [Paper](https://doi.org/10.1016/j.eswa.2015.02.009)
7. Amato, G., Carrara, F., Falchi, F., Gennaro, C., Meghini, C., & Vairo, C. (2017). *Deep learning for decentralized parking lot occupancy detection.* Expert Systems with Applications, 72, 327–334. [Paper](https://doi.org/10.1016/j.eswa.2016.10.055)
8. Chollet, F. *Transfer learning & fine-tuning.* Keras developer guides. [Guide](https://keras.io/guides/transfer_learning/)
