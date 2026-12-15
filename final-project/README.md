# Seat Occupancy Classification in University Study Spaces: Comparing Chair-Only and Chair-and-Table Views Using MobileNetV2 (SeatSense)

**CSC173 Intelligent Systems — Individual Final Project**  
*Mindanao State University – Iligan Institute of Technology (MSU-IIT)*  
**Student:** Rene Jr. C. Estrella, 2023-3418  
**Final technical report**  
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org) [![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange)](https://www.tensorflow.org/)

This report covers the frozen Session 06 evaluation and the SeatSense demo. [progress.md](progress.md) records development through Session 05 validation, and [proposal.md](proposal.md) describes the original experiment.

---

## Overview

In university study areas, an empty chair can still be unavailable when a student leaves a laptop, bag, or personal items on the assigned tabletop. **SeatSense** is a fixed-camera computer vision prototype that classifies each of three seats at a study table as `available`, `occupied`, or `with_belongings`, and estimates the number of available seats per photo.

The experiment compares three approaches on the same session-grouped splits.
- **Baseline A (Majority):** Always predicts the most frequent training label (`available`).
- **Baseline B (Chair-Only):** Frozen ImageNet-pretrained `MobileNetV2` + global average pooling + trainable 3-class softmax head on chair-only crops.
- **Approach C (Chair-and-Table):** Same architecture and training protocol on paired crops that add each seat's assigned tabletop (with 14-pixel tabletop block averaging for privacy).

### Dataset and evaluation design

The dataset contains 60 staged photos of three seats at one study table, with 10 photos per capture session. Each seat has a chair-only crop and a chair-and-table crop at `224×224`. Both crops, all seats from a photo, and all photos from a session stay in the same split.

| Split | Capture sessions | Photos | Labeled seats |
|---|---|---:|---:|
| Training | Sessions 01–04 | 40 | 120 |
| Validation | Session 05 | 10 | 30 |
| Held-out test | Session 06 | 10 | 30 |

The ImageNet MobileNetV2 backbone was frozen and only the three-class heads were trained. Both views used the same training settings, seed, and batch order, with augmentation disabled. Validation was used for early stopping. The saved heads were evaluated on Session 06 after the training protocol was fixed.

---

## Repository Structure (`final-project/`)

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
├── results/
│   └── pre_training_notes.txt           # Pre-training strap review and validation sensitivity protocol
├── images/
│   ├── dataset_distribution.png         # Session-grouped dataset split and class distribution
│   └── validation_results.png           # Session 05 validation metrics and confusion matrices
└── docs/
    ├── SeatSense-demo-preview.jpg       # Privacy-filtered study-region & demo preview (training example)
    └── SeatSense-gradio-comparison.png # Side-by-side Gradio results on the cleared example
```

*Raw photos (`data/raw/`), individual crops (`data/processed/`), and private stage archives are kept in private project storage.*

---

## Installation & Setup

The shared CLI scripts in `src/` were inspected with **Python 3.12** and trained using **TensorFlow 2.21.0**.

### 1. Create a virtual environment and install dependencies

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

---

## Running the Train & Validation Pipeline

> **Private dataset requirements:** Running the sensitivity check or main training/validation pipeline requires an **authorized local copy of the private SeatSense train/validation bundle** (`120` training seats across Sessions 01–04 and `30` validation seats from Session 05, formatted with `data/labels.csv` and paired `224×224` JPEGs under `data/processed/chair_only/` and `data/processed/chair_and_table/`). Rebuilding crops from scratch with `src/prepare_dataset.py` requires the **authorized raw photos (`data/raw/`) and verified photo-level CSV (`data/collection_verified.csv`)**.

Run all commands from the `final-project/` directory and always point `--output` / `--bundle` to a **new, unused scratch directory** so frozen artifacts under `models/` and `results/` stay intact.

### 1. Verify the train/validation input bundle (`check-train`)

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

### 2. Reproduce main training & Session 05 validation (`train`)

Trains both `chair_only` and `chair_and_table` classification heads on the `120` training seats using the frozen `MobileNetV2` backbone, evaluates both views plus the majority baseline on the `30` Session 05 validation seats, and writes a fresh `seatsense_heads.npz` and `training_results.json`:

```bash
python src/run_main_experiment.py train \
  --root /path/to/authorized-train-val-dataset \
  --config configs/training_main.json \
  --output /path/to/scratch/train-replay
```

### 3. Verify & reproduce the pre-training sensitivity check (`run_sensitivity.py`)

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

### 4. Rebuild paired crops from authorized raw photos (`prepare_dataset.py`)

If starting from an authorized copy of the raw study-table photos (`data/raw/`) and verified photo-level CSV:

```bash
python src/prepare_dataset.py \
  --source-project /path/to/authorized-raw-project \
  --collection /path/to/authorized-raw-project/data/collection_verified.csv \
  --config configs/roi_config.json \
  --bundle /path/to/scratch/prepared-dataset
```

### 5. Reproduce the frozen Session 06 test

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

---

## Session 05 Validation

Results below are recorded in [models/training_results.json](models/training_results.json) (seed 173, 30 validation seats across 10 photos, and 21 unavailable seats). See [progress.md](progress.md) for per-class precision/recall/F1, confusion matrices, the 3-seed sensitivity check, and the full experiment log.

| Approach | Epochs Run | False Availability Rate ↓ (Primary) | Available-Count MAE ↓ | Macro F1 ↑ (Target ≥ 0.80) | Accuracy ↑ |
|---|---:|---:|---:|---:|---:|
| **Baseline A:** Majority (`available`) | — | 100.0% (21/21) | 2.1 | 0.1538 | 30.0% (9/30) |
| **Baseline B:** Chair-Only (`MobileNetV2`) | 14 | 23.8% (5/21) | 0.5 | **0.8144** | 80.0% (24/30) |
| **Approach C:** Chair-and-Table (`MobileNetV2`) | 20 | **19.0% (4/21)** | **0.4** | 0.8084 | 80.0% (24/30) |

---

## Session 06 Held-Out Results

Session 06 contains 30 seats across 10 photos. There are eight `available`, 18 `occupied`, and four `with_belongings` seats. **False availability** is the number of unavailable seats predicted as `available` divided by the 22 truly unavailable seats. Available-count MAE is the average absolute error in the number of available seats per photo.

| Approach | False availability (primary) | Available-count MAE (seats/photo) | Macro F1 | Accuracy |
| --- | --- | --- | --- | --- |
| Majority | 100.0% (22/22) | 2.2 | 0.1404 | 26.7% (8/30) |
| Chair-only | 9.1% (2/22) | 0.2 | 0.7475 | 83.3% (25/30) |
| Chair-and-table | **0.0% (0/22)** | **0.0** | **0.8788** | **90.0% (27/30)** |

The chair-and-table model reached the proposal’s **0.80 macro F1 target** on the held-out session.

### Per-class scores (precision / recall / F1)

| True class (support) | Majority | Chair-only | Chair-and-table |
| --- | --- | --- | --- |
| available (8) | 0.267 / 1.000 / 0.421 | 0.800 / 1.000 / 0.889 | 1.000 / 1.000 / 1.000 |
| occupied (18) | 0.000 / 0.000 / 0.000 | 1.000 / 0.833 / 0.909 | 1.000 / 0.833 / 0.909 |
| with_belongings (4) | 0.000 / 0.000 / 0.000 | 0.400 / 0.500 / 0.444 | 0.571 / 1.000 / 0.727 |

### Confusion counts

Each cell lists predictions in the order `available`, `occupied`, `with_belongings`.

| True class (support) | Majority | Chair-only | Chair-and-table |
| --- | --- | --- | --- |
| available (8) | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 |
| occupied (18) | 18 / 0 / 0 | 0 / 15 / 3 | 0 / 15 / 3 |
| with_belongings (4) | 4 / 0 / 0 | 2 / 0 / 2 | 0 / 0 / 4 |

### Error analysis

- **Tabletop-only belongings.** Both false-availability errors from the chair-only model came from unoccupied seats with laptops on the assigned tabletop. The chair-and-table model classified both as `with_belongings`. Both models correctly labeled the six occupied seats that also had tabletop-only items. The comparison on unoccupied tabletop-only items is based on two examples.
- **Occupied seats.** Each model correctly labeled 15 of 18 occupied seats. With the tabletop added, two occupied seats were recovered and two other occupied seats were newly classified as `with_belongings`. Both views made that error on one common seat. All of those predictions still counted the seat as unavailable.
- **Available-seat count.** The chair-and-table model matched the actual available-seat count in all 10 photos. The chair-only model averaged 0.2 seats of absolute count error per photo.

The results support using the chair-and-table view for estimating availability at this study table. The evidence comes from one fixed camera setup and one capture day. A separate-day evaluation is future work.

### Inference timing

Median CPU inference was **251.7 ms** for chair-only and **249.4 ms** for chair-and-table. Each median uses 30 single-crop measurements after three warm-up calls. The timed step was input preprocessing and the model forward pass for an already decoded crop.

---

## Gradio Demo in Colab

The comparison cell in the authorized `notebooks/05_seatsense_demo.ipynb` uses the same frozen models and preprocessing as the existing notebook demo. It shows each model’s annotated image, three seat labels, and estimated available-seat count side by side.

1. Open the authorized notebook in Colab and run **Load the verified SeatSense assets**.
2. At the bottom, enable `ENABLE_COLAB_SHARE` and run **Compare both SeatSense views with Gradio**. Set a temporary password, open the generated link, and sign in as `seatsense`.
3. Choose **Use cleared example** or upload a JPEG or PNG taken from the configured camera position. The demo checks alignment before it produces seat labels.

Both models predicted **1 of 3 seats available** on the cleared training example shown below.

![SeatSense Gradio results for the chair-only and chair-and-table models, with three seat labels and one available seat in each panel](docs/SeatSense-gradio-comparison.png)

The notebook’s bundled example crops are kept in the authorized notebook. Use the cleared preview when sharing a public illustration of the demo.

---

## Privacy, Scope & Attribution

- **Privacy controls.** Preview images mask areas outside the study regions and use 14-pixel block averaging to limit fine detail on the tabletop. Crops omit EXIF metadata. Raw photos, individual crops, and run artifacts containing private details are kept in private project storage.
- **Evaluation scope.** The photos were staged at one MSU-IIT study table. Seats from the same photo share a scene, and objects or people can recur across sessions. Small tabletop items and belongings near seat boundaries can remain ambiguous.
- **AI-use disclosure.** ChatGPT and coding assistants helped brainstorm the proposal, review documentation and reported metrics, organize charts and report sections, and implement and smoke-test the Gradio comparison cell. The student carried out the data collection, labeling, and original model experiments.

## References

1. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.
2. Deng, J., et al. (2009). *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR 2009.
3. TensorFlow / Keras `MobileNetV2` API documentation: https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2
