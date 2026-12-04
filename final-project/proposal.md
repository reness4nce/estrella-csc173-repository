# CSC173 Deep Computer Vision Project Proposal

**Student:** Rene Jr. C. Estrella, 2023-3418  
**Date:** December 4, 2026

## 1. Project Title

Seat Occupancy Classification in University Study Spaces: Comparing Chair-Only and Chair-and-Table Views Using MobileNetV2

## 2. Problem Statement

The real-world computer vision problem of my project addresses the day-to-day experiences of students, especially at MSU-IIT when visiting the university study spaces and sometimes arrive at a study area and find that all the seats are taken. A chair can look empty while someone’s bag is on it or a laptop and personal belongings are on the part of the table that goes with it. A photo of the chair alone can miss items on the table and make the seat look available. I will test whether including the assigned table area helps a computer vision model classify the seat more accurately.

## 3. Objectives

- Train two MobileNetV2 classifiers. One will use chair-only crops, and the other will use crops that include the chair and its assigned table area.
- Build a notebook that prepares the images, trains and validates both models, and evaluates them on a held-out session, and compares how often each marks an unavailable seat as available.
- Report macro F1 as a secondary measure of performance across the three seat states. I will aim for 0.80 macro F1 for the chair-and-table model and report the actual results for both models.
- Demonstrate the system on a photo by labeling three seats, displaying their model scores, and showing the estimated number of available seats.

## 4. Dataset Plan

I will take 60 staged photos of three seats at one table using a phone in a fixed position. I will take 10 photos per session across six sessions. The 60 photos will give me 180 labeled seat instances. For each seat in a photo, I will make two crops with the same label and sample ID. One crop will show the chair only, and the other will show the chair and its assigned table area.

- **`available`** means nobody is seated and the chair and assigned table area are clear.
- **`occupied`** means someone is seated, whether or not belongings are present.
- **`with_belongings`** means nobody is seated and belongings are clearly placed on the chair, its assigned table area, or both.

I will vary lighting, people, belongings, and which seats are in use. I will include photos with zero to three available seats and record where belongings are placed. I will get permission to use the space and consent from participants, frame photos to avoid identifiable faces, and keep raw photos private.

I will use four sessions for training, one for validation, and one for testing. Both crops from a seat and all seats from the same photo will stay in the same split. I will check that all three labels appear in each split and that the held-out session includes belongings placed only on the table.

## 5. Technical Approach

I will use Python and TensorFlow/Keras in Jupyter or Google Colab. I will mark fixed crop boundaries for the three seats, resize and pad each crop to 224 × 224 while keeping its aspect ratio, and apply MobileNetV2 preprocessing. The model will use a frozen ImageNet-pretrained MobileNetV2, global average pooling, and a trainable three-class classification head. [MobileNetV2 documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2)

- **Baseline A** always predicts the most common label in the training set.
- **Baseline B** trains MobileNetV2 on chair-only crops.
- **Approach C** trains MobileNetV2 on chair-and-table crops.

For B and C, I will use the same photos, labels, session splits, training settings, and random seed. I will use the same augmentation policy on training data only and use validation results for early stopping. I will compare all three approaches on the held-out session.

My primary metric is the false availability rate. For each approach, I will divide the number of truly unavailable seats marked as available by the total number of truly unavailable seats. I will report both counts and the percentage. I will also report how many seats with belongings only on the table were incorrectly marked available. I will use macro F1 as a secondary metric because it gives all three seat states equal weight. I will also report accuracy, per-class precision, recall and F1, confusion matrices, and the average absolute error in the available-seat count per photo. I will measure inference time for both MobileNetV2 models on the same hardware.

Architecture sketch — Seat crop → resize and preprocess → frozen MobileNetV2 → global average pooling → three-class prediction.

Hardware — I plan to train and evaluate both models in Google Colab using the same runtime. 

## 6. Expected Challenges & Mitigations

- **Small dataset.** I will vary belongings, lighting, and layouts across sessions and report what the models miss on the held-out session.
- **Belongings between seats.** I will review unclear cases separately. The labels describe visible conditions at the time of the photo.
- **Fixed camera angle.** I will mark the phone and chair positions and check both crop designs before collecting the full dataset. The demo will support this setup.

## 7. Feasibility

I believe this project is manageable for me in two weeks. It covers one table, three seats and 60 photos. Both models use a frozen MobileNetV2, so only a small classification head is trained, using Google Colab. It needs a phone, a fixed mount, permission to use the space and consenting volunteers.

## 8. Timeline

1. **Week 1.** Set up the camera, pilot both crop designs, collect the 60 photos, label the seats, and assign the sessions to training, validation, or testing.
2. **Week 2.** Run the majority-class baseline, train and validate both MobileNetV2 models, and evaluate all three approaches on the held-out session. Review the errors, document the results, and finish the notebook demo.

## AI Use Disclosure

I used ChatGPT in brainstorming computer vision ideas and help organize this proposal.