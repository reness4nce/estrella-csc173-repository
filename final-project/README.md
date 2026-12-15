# Seat Occupancy Classification in University Study Spaces: Comparing Chair-Only and Chair-and-Table Views Using MobileNetV2 (SeatSense)

**CSC173 Intelligent Systems — Individual Final Project**  
*Mindanao State University – Iligan Institute of Technology (MSU-IIT)*  
**Student:** Rene Jr. C. Estrella, 2023-3418  
**Semester:** First Semester, AY 2026–2027  
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org) [![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange)](https://www.tensorflow.org/)

## Abstract

An empty chair at a university study table may still be unavailable when someone leaves a laptop or other belongings on its assigned tabletop. SeatSense estimates availability for three seats from a fixed-camera image at one MSU-IIT study table. The dataset contains 60 staged photos and 180 labeled seat instances collected in six sessions on one day. Each seat has a chair-only crop and a paired chair-and-table crop. Both models used a frozen ImageNet-pretrained MobileNetV2 backbone and a trained three-class head to predict available, occupied, or with belongings. The experiment held training settings constant across the two views and included a majority-class baseline.

On the held-out session, adding the tabletop reduced false availability from 9.1% (2 of 22 unavailable seats) to 0% (0 of 22), increased macro F1 from 0.7475 to 0.8788, and reduced availability count error from 0.2 to 0.0 seats per photo. Both errors corrected by the wider crop involved unattended laptops. The project contributes a paired comparison of the two crop views, an analysis of seat-level errors, and a Gradio demo that displays both models’ predictions side by side. Evaluation covered one table, one camera position, and one capture day.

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

The [proposal](proposal.md) describes the original experiment. The [progress report](progress.md) records development through Session 05 validation.

## Related Work

Sandler et al. [1] introduced MobileNetV2 as an efficient convolutional architecture for mobile vision. SeatSense uses the Keras implementation [3] with ImageNet weights [2] and trains a small head on the study-table data. The project tests whether the image region changes availability estimates when the backbone, labels, split, and training settings are held constant.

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

The preprocessing pipeline aligns each scene, masks regions outside the crop, applies 14-pixel block averaging to the tabletop, and resizes and pads each crop to preserve aspect ratio. Training used the original paired crops with augmentation disabled.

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

Session 06 contains 30 seats across 10 photos. Eight are `available`, 18 are `occupied`, and four are `with_belongings`. The false availability denominator is the 22 occupied or belongings-held seats.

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

#### Gradio Demo in Colab

The comparison cell in the [SeatSense notebook](notebooks/05_seatsense_demo.ipynb) uses the frozen classifiers and the same preprocessing as the evaluation. It shows each model’s annotated image, three seat labels, and estimated available-seat count side by side.

1. Open the notebook in Colab and run **Load the verified SeatSense assets**.
2. At the bottom, enable `ENABLE_COLAB_SHARE` and run **Compare both SeatSense views with Gradio**. Set a temporary password, open the generated link, and sign in as `seatsense`.
3. Choose **Use cleared example** or upload a JPEG or PNG taken from the configured camera position. The demo checks alignment before it produces seat labels.

Both models predicted **1 of 3 seats available** on the cleared training example shown below.

![SeatSense Gradio results for the chair-only and chair-and-table models, with three seat labels and one available seat in each panel](docs/SeatSense-gradio-comparison.png)

## Discussion

### Error Analysis

- **Tabletop-only belongings.** Both false-availability errors from the chair-only model came from unoccupied seats with laptops on the assigned tabletop. The chair-and-table model classified both as `with_belongings`. Both models correctly labeled the six occupied seats that also had tabletop-only items. The comparison on unoccupied tabletop-only items is based on two examples.
- **Occupied seats.** Each model correctly labeled 15 of 18 occupied seats. With the tabletop added, two occupied seats were recovered and two other occupied seats were newly classified as `with_belongings`. Both views made that error on one common seat. All of those predictions still counted the seat as unavailable.
- **Available-seat count.** The chair-and-table model matched the actual available-seat count in all 10 photos. The chair-only model averaged 0.2 seats of absolute count error per photo.

### Limitations

The six sessions came from one staged capture day at one study table. Seats in the same photo share lighting and camera geometry, and people or belongings can recur across sessions. The two unoccupied tabletop-only cases provide limited evidence about other types of belongings. Small items and objects near seat boundaries can still be ambiguous. The demo checks alignment before inference because the crop geometry depends on the configured table and camera position.

## Ethical Considerations

- **Privacy.** The previews mask the scene outside the configured study regions and reduce tabletop detail through block averaging. Crops omit EXIF metadata. Raw photos, the full crop dataset, and private run artifacts are stored privately. The public demo uses the cleared example.
- **Representativeness.** The staged dataset represents one table and limited variation in people, belongings, and lighting. Accuracy at other locations or on a different capture day remains unmeasured.
- **Responsible use.** SeatSense estimates visible availability for study spaces. Individual tracking would repurpose the images for surveillance. Any use beyond the prototype would require authorization for the location and image use.
- **AI-use disclosure.** ChatGPT and coding assistants helped brainstorm the proposal, review documentation and reported metrics, organize charts and report sections, and implement and smoke-test the Gradio comparison cell. The student carried out the data collection, labeling, and original model experiments.

## Conclusion

Adding the assigned tabletop improved held-out availability estimates at the configured table. The chair-and-table model reached the macro F1 target and matched the available-seat count in all 10 Session 06 photos. A separate-day evaluation with varied lighting and more tabletop-only items would test whether those results hold under changed conditions. Additional tables and camera setups would help measure how much the current estimates depend on the original geometry.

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

*Note: Running training or sensitivity fits requires access to the public ImageNet `MobileNetV2` weights cached or downloaded by `tf.keras` on first use. Input validation checks (`check-train`, `--check-inputs`) run without importing TensorFlow.*

The trained heads are in [models/seatsense_heads.npz](models/seatsense_heads.npz). Keras loads the ImageNet backbone from its cache or downloads it on first use.

### Reproduce the Experiments

> **Private dataset requirements:** Running the sensitivity check or main training/validation pipeline requires an **authorized local copy of the private SeatSense train/validation bundle** (`120` training seats across Sessions 01–04 and `30` validation seats from Session 05, formatted with `data/labels.csv` and paired `224×224` JPEGs under `data/processed/chair_only/` and `data/processed/chair_and_table/`). Rebuilding crops from scratch with `src/prepare_dataset.py` requires the **authorized raw photos (`data/raw/`) and verified photo-level CSV (`data/collection_verified.csv`)**.

Run all commands from the `final-project/` directory and always point `--output` / `--bundle` to a **new, unused scratch directory** so frozen artifacts under `models/` and `results/` stay intact.

#### 1. Verify the train/validation input bundle (`check-train`)

`src/run_main_experiment.py` (CLI entry point `main()`, line 244) enforces a stage-scoped dataset root containing **only** the `train` and `validation` splits (`120` training seats and `30` validation seats, with all 3 seats per photo and both crop views present):

```bash
python src/run_main_experiment.py check-train \
  --root /path/to/authorized-train-val-dataset \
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
  --root /path/to/authorized-train-val-dataset \
  --config configs/training_main.json \
  --output /path/to/scratch/train-replay
```

#### 3. Verify & reproduce the pre-training sensitivity check (`run_sensitivity.py`)

Runs the validation-only 3-seed check (`seeds = 173, 344, 899`) comparing keeping all `120` training seats vs. excluding `S02_IMG008_seat_2` (`119` seats) on `chair_only` crops:

```bash
# Lightweight input verification (no TensorFlow import)
python src/run_sensitivity.py \
  --project-root /path/to/authorized-train-val-dataset \
  --config configs/training_sensitivity.json \
  --labels /path/to/authorized-train-val-dataset/data/labels.csv \
  --check-inputs

# Full 3-seed validation sensitivity run
python src/run_sensitivity.py \
  --project-root /path/to/authorized-train-val-dataset \
  --config configs/training_sensitivity.json \
  --labels /path/to/authorized-train-val-dataset/data/labels.csv \
  --output /path/to/scratch/sensitivity-replay.json
```

#### 4. Rebuild paired crops from authorized raw photos (`prepare_dataset.py`)

If starting from an authorized copy of the raw study-table photos (`data/raw/`) and verified photo-level CSV:

```bash
python src/prepare_dataset.py \
  --source-project /path/to/authorized-raw-project \
  --collection /path/to/authorized-raw-project/data/collection_verified.csv \
  --config configs/roi_config.json \
  --bundle /path/to/scratch/prepared-dataset
```

#### 5. Reproduce the frozen Session 06 test

Use the authorized Session 06 stage with its original labels and paired crops. The `test` command loads the saved heads from `models/` and writes evaluation output to a new scratch directory.

```bash
python src/run_main_experiment.py check-test \
  --root /path/to/authorized-session-06-stage \
  --config configs/training_main.json \
  --output /path/to/unused-check-dir

python src/run_main_experiment.py test \
  --root /path/to/authorized-session-06-stage \
  --config configs/training_main.json \
  --checkpoint-dir models \
  --output /path/to/scratch/session-06-replay
```

### Repository Structure

```text
final-project/
├── proposal.md                          # Project proposal and research design
├── progress.md                          # Validation-stage progress report & experiment log
├── README.md                            # Final report and reproduction commands
├── requirements.txt                     # Shared CLI script dependencies
├── src/
│   ├── prepare_dataset.py               # Alignment, privacy filtering, and paired 224×224 crop builder
│   ├── run_sensitivity.py               # 3-seed validation-only sensitivity check (chair_only)
│   └── run_main_experiment.py           # Main train/validation (and frozen test) CLI entry point
├── configs/
│   ├── roi_config.json                  # 1120×840 canvas, chair polygons, and per-photo tabletop alignment
│   ├── training_sensitivity.json        # Matched seeds (173, 344, 899) and sensitivity exclusion
│   └── training_main.json               # Main seed (173), hyperparameters, and session split protocol
├── models/
│   ├── seatsense_heads.npz              # Trained 3-class softmax head weights (chair_only & chair_and_table)
│   └── training_results.json            # Session 05 validation metrics & checkpoint fingerprint (test_evaluated: false)
├── notebooks/
│   └── 05_seatsense_demo.ipynb         # Colab inference and Gradio comparison
├── results/
│   └── pre_training_notes.txt           # Pre-training strap review and validation sensitivity protocol
├── images/
│   ├── dataset_distribution.png         # Session-grouped dataset split and class distribution
│   ├── seatsense-architecture.png      # SeatSense inference pipeline diagram
│   └── validation_results.png           # Session 05 validation metrics and confusion matrices
└── docs/
    ├── SeatSense-demo-preview.jpg       # Privacy-filtered study-region & demo preview (training example)
    └── SeatSense-gradio-comparison.png # Side-by-side Gradio results on the cleared example
```

## References

1. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR. [Paper](https://arxiv.org/abs/1801.04381)
2. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR. [Paper](https://doi.org/10.1109/CVPR.2009.5206848)
3. TensorFlow. *tf.keras.applications.MobileNetV2.* [Keras API documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2)
