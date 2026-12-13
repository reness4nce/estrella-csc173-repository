# CSC173 Deep Computer Vision Project Progress Report

**Project:** SeatSense — Seat Occupancy Classification in University Study Spaces: Comparing Chair-Only and Chair-and-Table Views Using MobileNetV2  
**Student:** Rene Jr. C. Estrella, 2023-3418  
**Date:** December 13, 2026  
**Repository:** [https://github.com/reness4nce/estrella-csc173-repository](https://github.com/reness4nce/estrella-csc173-repository) (`final-project/`)

---

## 📊 Current Status

| Milestone | Status | Notes |
|-----------|--------|-------|
| Data Collection & Labeling | ✅ Completed | 60 staged photos across 6 sessions (180 verified seat instances, 3 seats/photo) |
| ROI Alignment & Paired Preprocessing | ✅ Completed | 360 paired 224×224 crops (180 `chair_only`, 180 `chair_and_table`), 14-px tabletop privacy filter, EXIF removed |
| Dataset Audit & Sensitivity Check | ✅ Completed | 900 cross-split pairs screened (0 duplicates); 3-seed validation check completed for `S02_IMG008_seat_2` |
| Baseline & Model Training (Val: Session 05) | ✅ Completed | Majority baseline + frozen MobileNetV2 `chair_only` (14 epochs) and `chair_and_table` (20 epochs) validated on Session 05 |
| Held-Out Test Results (Session 06) | 🔒 Reserved for Final Report | Frozen Session 06 (10 photos / 30 seats) results are reserved for the final report |
| Final Documentation & Demo Packaging | ⏳ In Progress | Setup `README.md`, `requirements.txt`, and demo preview ready; full technical report (with Session 06 results) and presentation packaging in progress |

---

## 1. Dataset Progress

- **Total source photos & paired crops:** 60 staged study-table photos (`4032×3024`; 51 JPEG, 9 MPO) across 6 sessions (10 photos/session, 3 fixed seat positions/photo), producing **180 labeled seat instances** and **360 paired `224×224` crops** (`180` `chair_only` + `180` `chair_and_table`).
- **Session-grouped Train / Val / Test split (66.7% / 16.7% / 16.7%):**
  - **Train (Sessions 01–04):** 40 photos / 120 seats (`48` `available`, `41` `occupied`, `31` `with_belongings`; includes `14` table-only `with_belongings` seats)
  - **Validation (Session 05):** 10 photos / 30 seats (`9` `available`, `8` `occupied`, `13` `with_belongings`; includes `5` table-only `with_belongings` seats)
  - **Held-Out Test (Session 06 — Frozen):** 10 photos / 30 seats (`8` `available`, `18` `occupied`, `4` `with_belongings`; includes `2` table-only `with_belongings` seats)
  - *Grouping & leakage audit:* All 3 seats of each photo, both crop views, and all photos within a session stay together in the same split. Screening 900 cross-split pairs via 63-bit perceptual hash and aligned RGB MAE confirmed **0 exact or cross-split near-duplicates**.
- **Classes implemented (3):**
  - `available` — no seated person and clear chair and assigned tabletop area.
  - `occupied` — seated person present (with or without belongings).
  - `with_belongings` — no seated person, with personal items on the chair, assigned tabletop, or both.
- **Preprocessing applied:**
  - Primary-frame decode and EXIF orientation normalization (`Pillow` `ImageOps.exif_transpose`), rescaled to `1120×840`.
  - Per-photo similarity-transform alignment from static fixtures to two approved empty training references (`S01_IMG001`: 30 frames; `S04_IMG010`: 30 frames; max per-photo median residual `2.39 px`) while keeping approved chair polygons fixed.
  - Paired polygon masking sharing identical chair pixels and crop envelopes across both views; uniform **14-pixel block averaging** over tabletop regions for privacy; letterbox padding to `224×224` (EXIF stripped); MobileNetV2 input preprocessing.
  - **Protocol note:** Both models used the same training settings, seed, and batch order, with augmentation disabled (`none`). Raw photos and individual crops remain private.

**Dataset split and session audit:**

![SeatSense Dataset Distribution](images/dataset_distribution.png)

**Privacy-filtered study-region & demo preview (included training example):**

![SeatSense Demo Preview](docs/SeatSense-demo-preview.jpg)

*Non-study pixels are masked and tabletop regions are block-averaged for privacy. This preview illustrates a training example where Seat 3 has an empty chair but a tabletop item, flagged as `with_belongings` (1 of 3 seats available).*

---

## 2. Training & Validation Progress

### Model Setup & Training Configuration
- **Backbone & Head:** Frozen ImageNet-pretrained `MobileNetV2` (`include_top=False`, global average pooling → 1,280-dim features) + trainable 3-class `Dense(3, activation="softmax")` head.
- **Optimization & Controls:** TensorFlow `2.21.0` (Google Colab CPU), deterministic ops, fixed seed `173`, identical permuted batch order across both views, batch size `16`, Adam (`lr = 0.001`), sparse categorical cross-entropy, max `20` epochs, early stopping (`patience = 4` on `val_loss`, `restore_best_weights=True`).
- **Convergence:** `chair_only` stopped early at **14 epochs**; `chair_and_table` completed all **20 epochs**. *(Per-epoch loss histories were not saved to disk by the training CLI; validation comparison and confusion matrices from `models/training_results.json` are shown below.)*

**Validation Comparison & Confusion Matrices (Session 05 — 30 Seats, 21 Unavailable):**

![SeatSense Validation Results](images/validation_results.png)

### Validation Metrics (Session 05 Only — Session 06 Reserved for Final Report)

Because SeatSense is a 3-class classification task (not object detection), progress is tracked using the metrics defined in `proposal.md`: **False Availability Rate (primary)**, **Macro F1 (secondary, target ≥ 0.80)**, **Available-Count MAE**, and **Accuracy**.

| Approach | Epochs Run | False Availability Rate ↓ (Primary) | Available-Count MAE ↓ (seats/photo) | Macro F1 ↑ (Target ≥ 0.80) | Accuracy ↑ |
|---|---:|---:|---:|---:|---:|
| **Baseline A:** Majority (`available`) | — | 100.0% (21/21) | 2.1 | 0.1538 | 30.0% (9/30) |
| **Baseline B:** Chair-Only (MobileNetV2) | 14 | 23.8% (5/21) | 0.5 | **0.8144** | 80.0% (24/30) |
| **Approach C:** Chair-and-Table (MobileNetV2) | 20 | **19.0% (4/21)** | **0.4** | 0.8084 | 80.0% (24/30) |

**Per-Class Validation Breakdown (Session 05):**

| Class (Support) | Chair-Only (P / R / F1) | Chair-and-Table (P / R / F1) |
|---|---|---|
| `available` (n = 9) | 0.643 / 1.000 / 0.783 | **0.692 / 1.000 / 0.818** |
| `occupied` (n = 8) | **1.000 / 0.875 / 0.933** | 1.000 / 0.750 / 0.857 |
| `with_belongings` (n = 13) | 0.889 / 0.615 / 0.727 | 0.818 / **0.692 / 0.750** |

### Pre-Training Sensitivity Check (`S02_IMG008_seat_2`, Chair-Only Validation)
Before main training, a spill-over audit identified one training sample (`S02_IMG008_seat_2`) where two short backpack strap tips entered the top edge of the `chair_only` crop. A paired 3-seed sensitivity check (`seeds = 173, 344, 899`) compared keeping all `120` training seats vs. excluding that sample (`119` seats) on Session 05 validation:
- **Kept mean val Macro F1:** `0.8024` (`0.8144`, `0.8144`, `0.7785`) vs. **Excluded mean val Macro F1:** `0.8144` (`0.8144` across all 3 seeds).
- **Absolute mean paired gap:** `0.0120` ≤ pooled within-condition SD (`0.0147`) → **immaterial** under the prespecified rule, so all 120 training seats were retained.

### Experiment Log (Up to Validation)

| Run ID | Stage | Script & Config | Key Settings | Outcome (Session 05 Val / Audit) |
|---|---|---|---|---|
| **EXP-01** | Paired Dataset Build & Audit | `src/prepare_dataset.py` · `configs/roi_config.json` | 60 photos → 180 seats / 360 paired `224×224` crops, similarity alignment, 14-px tabletop block averaging, EXIF stripped | Max alignment residual `2.39 px`; 900 cross-split pairs screened (`0` duplicates); 1 strap-intrusion case flagged (`S02_IMG008_seat_2`) |
| **EXP-02** | Pre-Training Sensitivity Check | `src/run_sensitivity.py` · `configs/training_sensitivity.json` | `chair_only`, frozen MobileNetV2, seeds `173 / 344 / 899`, kept (`120`) vs. excluded (`119`), Adam `1e-3`, batch `16`, patience `4` | Kept mean Macro F1 `0.8024` vs. Excluded `0.8144`; gap `0.0120 ≤ 0.0147` SD → immaterial; kept all 120 train seats |
| **EXP-03** | Baseline A: Majority Class | `src/run_main_experiment.py` · `configs/training_main.json` | Always predict most frequent training class (`available`, 48/120) | Val Macro F1 `0.1538`, Accuracy `30.0%`, False Availability `100.0%` (`21/21`), MAE `2.1` |
| **EXP-04** | Baseline B: Chair-Only | `src/run_main_experiment.py` · `configs/training_main.json` | Frozen MobileNetV2 + Dense(3), seed `173`, `augmentation: none`, early stopped at `14` epochs | Val Macro F1 `0.8144`, Accuracy `80.0%`, False Availability `23.8%` (`5/21`), MAE `0.5` |
| **EXP-05** | Approach C: Chair + Table | `src/run_main_experiment.py` · `configs/training_main.json` | Frozen MobileNetV2 + Dense(3), seed `173`, identical batch order, `augmentation: none`, `20` epochs | Val Macro F1 `0.8084`, Accuracy `80.0%`, False Availability `19.0%` (`4/21`), MAE `0.4` (checkpoint saved to `models/seatsense_heads.npz`) |

### Key Validation Takeaways (So Far)
- Both MobileNetV2 views strongly outperform the majority baseline and exceed the `0.80` Macro F1 benchmark on Session 05 validation (`0.8144` chair-only, `0.8084` chair-and-table).
- On the **primary metric**, adding the assigned tabletop reduced false availability from **5/21 (23.8%) to 4/21 (19.0%)**, raised `with_belongings` recall (`61.5%` → `69.2%`), and lowered photo available-count MAE (`0.5` → `0.4`).
- On validation, `chair_and_table` misclassified 2 `occupied` seats as `with_belongings` (vs. 1 for `chair_only`)—both still correctly treated as unavailable—while 4 of 13 `with_belongings` seats remained misclassified as `available`. Held-out Session 06 results are reserved for the final report.

---

## 3. Working Implementation & Artifacts in This Repository

To support reproducibility while keeping participant photos private, the following working implementation files are included in `final-project/`:
- **Setup & run instructions:** `README.md` (environment setup and train/validation reproduction commands) and `requirements.txt` (`tensorflow==2.21.0`, `numpy`, `Pillow`).
- **Pipeline scripts:** `src/prepare_dataset.py` (alignment, privacy filtering, paired cropping), `src/run_sensitivity.py` (3-seed validation sensitivity check), and `src/run_main_experiment.py` (deterministic training and frozen evaluation CLI).
- **Frozen configurations:** `configs/roi_config.json`, `configs/training_sensitivity.json`, and `configs/training_main.json`.
- **Trained classification heads & validation record:** `models/seatsense_heads.npz` (trained 3-class softmax heads only; ImageNet MobileNetV2 backbone is loaded via `tf.keras`), `models/training_results.json` (`test_evaluated: false`), and `results/pre_training_notes.txt` (trimmed public validation-stage protocol note).
- **Private assets kept offline:** Raw photos (`data/raw/`), individual crops (`data/processed/`), and stage archives remain stored privately to protect study-space participant privacy.

---

## 4. Feedback Response & Proposal Adjustments

No formal instructor feedback on `proposal.md` has been received yet; if comments are provided after this progress check, they will be incorporated before final submission. In the meantime, the following adjustments were made in response to pre-training dataset audits and proposal risk checks:
- **Deterministic comparison without augmentation:** While `proposal.md` initially noted training augmentation, both models used the same training settings, seed, and batch order, with augmentation disabled (`none`), isolating the crop view (`chair_only` vs. `chair_and_table`) as the variable under comparison.
- **Modular CLI scripts + notebooks:** Rather than putting preprocessing, sensitivity checks, training, and demo inside one monolithic notebook, the implementation was structured into reusable CLI scripts (`src/`) plus dedicated EDA/demo notebooks for cleaner reproducibility and split isolation.
- **Added privacy filtering & alignment verification:** Added per-photo similarity-transform alignment (`≤ 2.39 px` median residual), 14-px tabletop block averaging, EXIF stripping, and a 3-seed pre-training sensitivity check for `S02_IMG008_seat_2` before running the main models.

---

## 5. Challenges Encountered & Solutions

| Issue | Status | Resolution |
|---|---|---|
| Backpack strap intrusion in `chair_only` crop (`S02_IMG008_seat_2`) | ✅ Resolved | Audited all 21 native `chair_only` crops for table-only `with_belongings` seats; ran a 3-seed paired sensitivity check confirming keeping the sample was immaterial (`0.0120 ≤ 0.0147` pooled SD). |
| Minor camera framing shifts across capture sessions | ✅ Resolved | Fitted per-photo similarity transforms from static room fixtures to two empty references (`S01_IMG001`, `S04_IMG010`; max median residual `2.39 px`) and visually checked all 60 frames including 6 low-anchor images. |
| Balancing tabletop privacy with belongings visibility | ✅ Mitigated | Applied uniform 14-px block averaging over tabletop polygons, stripped EXIF metadata from crops, and kept raw photos/crops private; documented the trade-off that coarse filtering can obscure very small tabletop objects. |
| Preventing cross-split data leakage on a single fixed table | ✅ Resolved | Enforced strict session-grouped splits keeping all 3 seats and paired crops together, and verified 0 exact or near-duplicate cross-split pairs across 900 screened pairs. |
| Mixed phone image formats (9 MPO, 51 JPEG) | ✅ Resolved | Handled consistently in `src/prepare_dataset.py` via Pillow `ImageOps.exif_transpose` reading primary frame 0. |
| Same-day, single-table scope & workflow updates from proposal | ⏳ Ongoing (Documented) | All 6 sessions were captured on one study table and capture day (Session 05 followed Session 04 by `63 s`), so evaluation is framed strictly as same-day, session-grouped. Modular CLI scripts + notebooks and `augmentation: none` were adopted for clean deterministic comparisons. |

---

## 6. Next Steps (Before Final Submission)

- [ ] Report the frozen **Session 06** held-out test results (30 seats / 10 photos, including the table-only belongings subset and single-crop CPU inference timing) in the final report.
- [ ] Analyze held-out Session 06 error cases and complete the final Results, Discussion, and Limitations write-up.
- [ ] Finalize and verify the standalone inference demo notebook (`notebooks/05_seatsense_demo.ipynb`) and prepare any required demo walkthrough/recording.
- [ ] Update `README.md` with final held-out Session 06 results, error analysis, and final technical report links.
- [ ] Sanitize public repository artifacts prior to final push (keep raw photos, processed crops, private archives, and private Colab links out of the public GitHub repository).
