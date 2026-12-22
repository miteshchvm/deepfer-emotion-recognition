# DeepFER: Facial Emotion Recognition Using Deep Learning

**A small CNN and a fine-tuned MobileNetV3 on 35,887 FER2013 faces, with a check for duplicated images, Grad-CAM heat maps and a real-time demo.**

| | |
|---|---|
| **Module** | Module 11: Deep Learning for Computer Vision |
| **Author** | Mitesh Chavan |
| **Date** | December 2026 |
| **GitHub repository** | https://github.com/miteshchvm/deepfer-emotion-recognition |
| **Presentation video** | link to be added |

| | |
|---|---|
| **63.5%** | test accuracy (7,066 images) |
| **0.539** | test macro-F1 |
| **62.7%** | accuracy on test images without a training copy |
| **77 FPS** | real-time inference on GPU (12.9 ms/face) |

## Contents

- Executive summary
- 1. Introduction: problem framing and objectives
- 2. The FER2013 dataset: provenance, integrity and leakage
- 3. Preprocessing and data augmentation
- 4. Experimental design, metrics and compute environment
- 5. Classical baselines: majority class and HOG + linear SVM
- 6. DeepFER-CNN: a convolutional network trained from scratch
- 7. Transfer learning with MobileNetV3-Small
- 8. Test results, model selection, TTA and ensemble
- 9. Error analysis: per-class metrics, confusion, calibration and misclassifications
- 10. Full test and clean test: the effect of copied images
- 11. Robustness: lighting, noise, blur, resolution and compression
- 12. Interpretability with Grad-CAM
- 13. Real-time system design and application demo
- 14. Ethical considerations and limitations
- 15. Conclusion and future work
- Appendix A: How to reproduce the results, and file map
- Appendix B: Data provenance, licence and references
- Appendix C: Presentation and interview questions

## Executive summary

DeepFER recognises facial expressions in images. It is trained on FER2013, a set of 35,887 grayscale faces of 48×48 pixels labelled with seven emotions (*angry, disgust, fear, happy, neutral, sad, surprise*). I compared three approaches: a classical HOG baseline with a linear classifier, a compact CNN trained from scratch, and a MobileNetV3-Small pretrained on ImageNet and fine-tuned on faces. The selected model was then scored on a held-out test set. I also checked per-class results, calibration, the effect of duplicated images, robustness to damaged images, Grad-CAM heat maps and speed.

| 63.5% | 0.539 | 62.7% | +12.3 pp |
| --- | --- | --- | --- |
| test accuracy · DeepFER-CNN + augmentation | test macro-F1 | clean-test accuracy (6,575 images) | accuracy gap, copied vs other images |

The selected model is DeepFER-CNN + augmentation. It was chosen by macro-F1 on the validation set, with predictions averaged over the image and its mirror image (flip test-time augmentation, TTA). On the full test set of 7,066 images it reaches 63.5% accuracy (95% bootstrap interval 62.4% to 64.6%) and 0.539 macro-F1 (0.523 to 0.553). Weighted-F1 is 0.623. HOG with a linear SVM reaches 46.5%, and always answering *happy* gives 25.8%. Averaging two models gives 62.6%, which is 1.0 points below the single model, so I did not select it.

> **542 of the 7,066 test images (7.67%) have an identical copy in the training pool**
>
> After the training pool is split, 491 of these copies are in the training part. On those 491 test images the model is 12.3 percentage points more accurate than on the other 6,575. The score without the copied images is 62.7% accuracy and 0.512 macro-F1. This is the number I would quote for new faces.
>

### Key findings

- **Duplicates.** The dataset contains 1,853 redundant copies (5.2%) in 1,516 groups, and 3,369 files (9.4%) belong to such a group. In 510 groups the same image is in both the training and the test folder, and 57 groups carry two different labels. The test images with a training copy are mostly *surprise* (26.5% of that class) and *disgust* (23.4%), and least often *neutral* (2.3%). I removed exact duplicates from the training pool before splitting it.
- **Model comparison.** The CNN trained from scratch reaches 63.5% test accuracy and 0.539 macro-F1. Fine-tuned MobileNetV3-Small reaches 53.4% after 6 epochs, and with a frozen backbone only 39.3%. MobileNet was still improving at its last epoch, so this result holds for a short training budget. It does not show that pretraining cannot help.
- **Augmentation.** At six epochs the CNN without augmentation was ahead: 59.9% validation accuracy and 0.495 macro-F1, against 57.2% and 0.458 for the augmented run at the same epoch. I did not test the plain version for longer, so I cannot claim that augmentation helped.
- **Errors.** The largest confusions are *sad* read as *neutral* (307 images, 27.0% of the class), *fear* as *sad*, and *angry* as *neutral*. *Happy* is the strongest class (F1 0.856) and *disgust* the weakest (F1 0.119, recall 6.3%).
- **Calibration.** The expected calibration error is 0.015, which is low. The confidence values follow the accuracy closely, and predictions with high confidence are slightly under-confident. A different population would need its own calibration.
- **Robustness.** Without retraining, noise costs 20.2 points of accuracy, blur 12.2 and JPEG compression 10.5. These three remove fine detail, and a 48×48 face has little of it to lose. Brighter and darker images cost only 3.4 and 2.0 points.
- **Speed.** Finding, cropping and classifying one face takes 12.9 ms on the RTX 5060 (77 FPS) and 15.1 ms on 8 CPU threads (66.4 FPS), including flip TTA.
- **Limits.** FER2013 has no labels for age, gender or ethnicity, so fairness between groups was not measured. The face detector is a basic one, robustness was tested with artificial damage only, and the reported results come from one run with seed 42.

### Scope

The project covers a data audit, two preprocessing pipelines, three model families, error analysis and a working pipeline with a command-line tool, a local web page and a webcam script. The figures and results quoted here come from the executed notebook. It is a course project on a small benchmark. It is not a finished emotion-recognition service or a medical tool, and it does not include a fairness audit.

### Deliverables

**Table 1.** Project files and where to find them

| Item | Location |
|---|---|
| Executed notebook (55 cells, 27 code) | `notebooks/DeepFER_Facial_Emotion_Recognition.ipynb` |
| Full report (Markdown, DOCX, PDF) | `reports/DeepFER_Report.md` · `.docx` · `.pdf` |
| Figures (20 PNGs) | `reports/figures/` |
| Result tables (CSV) and `results.json` | `reports/results/` · `models/results.json` |
| Best model, all checkpoints, model card | `models/best_model.pt` · `deepfer_cnn.pt` · `cnn_noaug.pt` (ablation) · `mobilenet_finetune.pt` · `mobilenet_probe.pt` · `model_metadata.json` |
| Test predictions | `models/test_predictions.csv` |
| Slides (20) | `slides/DeepFER_Slides.pptx` · `slides/DeepFER_Slides.pdf` |
| Real-time application | `scripts/predict_example.py` · `scripts/serve_demo.py` · `scripts/realtime_webcam.py` · `src/deepfer/infer.py` |
| GitHub repository | https://github.com/miteshchvm/deepfer-emotion-recognition |
| Presentation video | link to be added |

*Author: Mitesh Chavan · Date: December 2026 · Course: MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter, Module 11: Deep Learning for Computer Vision (Project ID 99).*

---

## 1. Introduction: problem framing and objectives

### 1.1 The problem

Facial expression recognition (FER) assigns an emotion category to an image of a face. A system that can do this could make interfaces more responsive, help a customer-service team notice frustration, support voluntary wellbeing check-ins or watch for signs of a tired driver. It is also easy to claim more than such a system can deliver, so this report spends as much space on the limits as on the score.

The task is hard. Expressions differ by small changes around the eyes, eyebrows and mouth. The same emotion looks different on different faces, at different angles and in different light. A photo shows a posed expression and not a person's inner state, and people do not always agree on the label. A model trained on 48×48 grayscale images from the web inherits all of these difficulties.

**Why deep learning?** Older systems used features designed by hand, such as HOG, LBP or Gabor filters, followed by a classifier. Those features describe local edges and textures, but they cannot learn which combination of brow, eye and mouth shapes separates *fear* from *surprise*. A convolutional neural network learns its features from the images. Small filters slide across the image and share their weights, and pooling makes the network tolerant of small shifts. With transfer learning, a network that already learned general visual features on ImageNet is adapted to faces.

**What the brief asks for.** The brief asks for a system that classifies seven emotions with CNN and transfer-learning techniques, applies preprocessing and augmentation, and reports accuracy, precision, recall and F1. It also asks for real-time processing, an application design, and a discussion of challenges and improvements. I added a check for duplicated images, because the dataset turned out to have many of them on both sides of the train/test split.

### 1.2 Objectives

1. **Data**: load the dataset from the brief, check the files, duplicates and leakage, and build a preprocessing pipeline for each of the two model families.
2. **Models**: train a custom CNN from scratch, adapt a pretrained ImageNet network, and explain the architecture and its compute cost.
3. **Training and evaluation**: train with augmentation, label smoothing, cosine annealing and early stopping, select by validation macro-F1, and report accuracy, precision, recall, F1, confusion, calibration and bootstrap intervals on the test set.
4. **Real-time use**: build a pipeline that finds, crops and classifies faces, measure its speed on GPU and CPU, and give it a usable interface.
5. **Interpretation and limits**: look at what drives a prediction with Grad-CAM, measure the effect of duplicates and image damage, and state the limits and ethical conditions.
6. **Documentation**: provide one executed notebook, a reusable source package, this report, slides and a model card.

### 1.3 Approach at a glance

**Table 2.** DeepFER at a glance

| Element | Choice |
|---|---|
| Task | 7-class facial expression classification (angry, disgust, fear, happy, neutral, sad, surprise) |
| Dataset | FER2013: 35,887 grayscale 48×48 faces, 28,821 in the training folder and 7,066 in the test folder |
| Cleaning | 1,261 exact copies removed from the training pool (MD5) |
| Splits | 24,804 train · 2,756 validation · 7,066 test (6,575 clean) |
| Baselines | Majority class, and HOG (900 features) + linear SVM |
| Deep models | DeepFER-CNN (1,174,439 params, from scratch) · MobileNetV3-Small (ImageNet, linear probe and partial fine-tune) |
| Inference | Flip test-time augmentation, a two-model ensemble, Haar-cascade face detection |
| Selection | Validation macro-F1 with flip TTA. The test set was not used for any choice |
| Main result | DeepFER-CNN + augmentation: 63.5% test accuracy, 0.539 macro-F1, and 62.7% accuracy on the clean test |
| Runtime | 17.8 minutes for the full notebook on NVIDIA GeForce RTX 5060 |

*The dataset comes from the Google Drive link in the project brief. Source and licence notes are in Appendix B.*

---

## 2. The FER2013 dataset: provenance, integrity and leakage

### 2.1 Provenance

The project brief (Project ID 99) links a Google Drive file. I downloaded it on 21 December 2026. It is a ZIP archive of 126,358,582 bytes (its SHA-256 is in `data/README.md`) and was extracted to `data/fer2013/`. It holds 28,821 images in a folder called `train` and 7,066 in a folder called `validation`, each sorted into seven emotion folders. I use `validation` as the test set. The archive contains the image tree twice. I extracted one copy and compared 200 random files with the other, and all 200 were identical.

This is not the split of the original release. FER2013 was published in 2013 with 28,709 training images and two test parts of 3,589 images each. The course file holds the same total of 35,887 images, divided differently. My scores can therefore not be compared directly with papers that report the original private test part. Where a chart or table says 'official', it means the split supplied with the course file.

FER2013 was introduced at an ICML 2013 workshop, *Challenges in Representation Learning* (Goodfellow et al., 2013), and distributed through Kaggle. The images were collected from the web, cropped and converted to grayscale. The labels are known to contain errors. The course file comes without an open licence, so I use it for coursework only and do not republish the images as a dataset (Appendix B).

### 2.2 Integrity checks

I decoded every JPEG with Pillow. There are 0 corrupt files and no empty images, and all 35,887 are 48×48 pixels in 8-bit grayscale. Brightness varies a lot. The median image mean is 130 on a scale of 0 to 255, with a range from 0 to 248. About 1.98% of the images are very dark (mean below 60) and 1.37% very bright (above 200). This is why I used brightness and contrast augmentation and tested robustness to lighting.

**Table 3.** FER2013 images by class and split

| Emotion | Train | Test | Total | Share |
|---|---|---|---|---|
| angry | 3,993 | 960 | 4,953 | 13.8% |
| disgust | 436 | 111 | 547 | 1.5% |
| fear | 4,103 | 1,018 | 5,121 | 14.3% |
| happy | 7,164 | 1,825 | 8,989 | 25.0% |
| neutral | 4,982 | 1,216 | 6,198 | 17.3% |
| sad | 4,938 | 1,139 | 6,077 | 16.9% |
| surprise | 3,205 | 797 | 4,002 | 11.2% |
| **Total** | **28,821** | **7,066** | **35,887** | **100.0%** |

*Imbalance ratio: 16.4:1 between the largest class (happy) and the smallest (disgust).*

![Figure 1. Class distribution. Happy has 7,164 training images and disgust 436, a ratio of 16.4 to 1. A model that always predicts happy already scores about 25.8% on the test set, so macro-F1 and per-class results are reported next to accuracy.](figures/fig_01_class_distribution.png)

*Figure 1. Class distribution. Happy has 7,164 training images and disgust 436, a ratio of 16.4 to 1. A model that always predicts happy already scores about 25.8% on the test set, so macro-F1 and per-class results are reported next to accuracy.*

![Figure 2. Six random training images per emotion. The faces are small and grainy. Some look mislabelled or show a mixed expression, which fits the conflicting labels found in the duplicate check.](figures/fig_02_sample_grid.png)

*Figure 2. Six random training images per emotion. The faces are small and grainy. Some look mislabelled or show a mixed expression, which fits the conflicting labels found in the duplicate check.*

![Figure 3. Brightness varies over almost the full range and differs between emotions. Section 11 tests how much lighting affects the model.](figures/fig_03_brightness_contrast.png)

*Figure 3. Brightness varies over almost the full range and differs between emotions. Section 11 tests how much lighting affects the model.*

### 2.3 Duplicates, label noise and train/test leakage

I compared the MD5 hash of every file to find exact duplicates. There are 1,853 redundant copies (5.2% of the dataset) in 1,516 groups, and 3,369 files (9.4%) belong to a group. Three numbers matter for the evaluation:

- 510 groups have the same image in both the training and the test folder.
- 542 of the 7,066 test images (7.7%) have an identical copy in the deduplicated training pool.
- 57 groups carry conflicting labels: the same image is labelled as two different emotions, so at least one label must be wrong.

The copies are not spread evenly (Figure 4b). *Surprise* has 211 of 797 test images with a copy (26.5%) and *disgust* 26 of 111 (23.4%), against 2.3% for *neutral* and 3.7% for *happy*.

![Figure 4. Duplicate check. Left: number of exact duplicates and of groups that cross the train/test split. Right: share of test images with a copy in the training pool, by emotion.](figures/fig_04_duplicates_leakage.png)

*Figure 4. Duplicate check. Left: number of exact duplicates and of groups that cross the train/test split. Right: share of test images with a copy in the training pool, by emotion.*

As a second check I computed a 64-bit difference hash (dHash) for every image and looked up the nearest training image of each test image. At distance 0, 588 test images (8.3%) match a training image, and at distance 2 or less 849 (12.0%). The labels agree for 87.3% of the pairs at distance 2 or less, but only for 57.8% at 6 or less. The median distance to the nearest neighbour is 8 of 64. The hash is coarse for such small images, so I used only exact MD5 copies for cleaning.

> **Decision: remove duplicates from training, keep the test set complete, and report a second score without the copied images**
>
> - The 28,821 training images become 27,560 after 1,261 exact copies are removed. A stratified 90/10 split then gives 24,804 for training and 2,756 for validation.
> - The test set keeps all 7,066 images. After the 90/10 split, 491 of them have a copy in the training part. The other 6,575 form the clean test set.
> - No validation image has an exact copy in the training part, so early stopping and model selection are not affected by exact copies.

---

## 3. Preprocessing and data augmentation

Each model family has its own pipeline. Both bring the image to a fixed size and normalise the pixel values, but they differ in resolution, number of channels and normalisation constants.

**Table 4.** Preprocessing and augmentation pipelines

| Stage | DeepFER-CNN (from scratch) | MobileNetV3-Small (transfer) |
|---|---|---|
| Input | 1×48×48 grayscale | 3×96×96 (grayscale replicated to RGB, 2× bilinear upscale) |
| Normalisation | mean 0.5 / std 0.5 → [-1, 1] | ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225) |
| Train augmentation | Horizontal flip p=0.5, affine ±10°, translate 8%, scale 0.92–1.08, shear 4°, brightness/contrast ±0.25, random erasing p=0.20 | Horizontal flip p=0.5, affine ±10°, translate 6%, scale 0.94–1.06, shear 3°, brightness/contrast ±0.20, random erasing p=0.15 |
| Evaluation / inference | Grayscale → resize 48 → normalise | Grayscale → resize 96 → ImageNet normalise |

*Augmentation is applied to the training images only. Flip TTA is a separate step at prediction time and always averages the same two views.*

**Why 96×96 for transfer learning?** The ImageNet filters were learned on photographs of 224×224 pixels. A 48×48 face is small for them. Doubling the size to 96×96 makes facial features larger relative to the filters without the cost of 224×224. The classifier head is replaced by one that takes the 576 pooled features and returns seven scores.

**Why this augmentation?** A mirrored face shows the same emotion. Small rotations, shifts and changes of scale imitate different head positions and framing. Brightness and contrast changes imitate different light. Random erasing hides a small block, so the network cannot depend on one facial region alone. Label smoothing (0.05) makes the targets softer, which is useful when some labels are wrong.

**Class imbalance.** I computed class weights from the training split (inverse frequency, normalised to mean 1): happy 0.24, neutral 0.35, sad 0.35, fear 0.44, angry 0.45, surprise 0.64, disgust 4.53. They are shown for reference and were not used in training. Weighting usually raises recall on rare classes at the cost of overall accuracy. I selected by macro-F1 instead, so the rare classes still influence which epoch is kept. A run with class weights was not tried.

![Figure 5. One training face and five random variations of it in each pipeline. The transfer pipeline receives the same face enlarged to 96×96. New random changes are drawn in every epoch.](figures/fig_05_augmentation_gallery.png)

*Figure 5. One training face and five random variations of it in each pipeline. The transfer pipeline receives the same face enlarged to 96×96. New random changes are drawn in every epoch.*

---

## 4. Experimental design, metrics and compute environment

### 4.1 Splits and protocol

- **Training pool.** The 28,821 training images are deduplicated to 27,560 and split 90/10 with stratification (seed 42) into 24,804 for training and 2,756 for validation.
- **Test.** The 7,066 test images are not used in training or selection. The clean test is the subset of 6,575 images without an exact copy in the training split.
- **Selection.** The model with the best validation macro-F1 (with flip TTA) is selected. No epoch, threshold or architecture was tuned on the test set.
- **Early stopping.** Patience is 5 epochs for the 15-epoch CNN and 4 for the shorter runs. The checkpoint with the best validation macro-F1 is kept.
- **Reproducibility.** All seeds are set to 42 and the split is always the same. GPU training is not exactly repeatable, so results change slightly from run to run. All models were trained four times with the same seed and settings. Test accuracy was 63.1%, 63.9% and 63.4% in the earlier runs and 63.5% in the last one, which is the one reported here. The later runs were made to correct labels, chart titles and punctuation, not to improve the score.

### 4.2 Metrics

- **Accuracy** is easy to understand but misleading when one class is 16 times larger than another. Always answering *happy* already gives 25.8%.
- **Macro-F1** is the plain average of the seven F1 scores. Every emotion counts equally. It is the selection criterion.
- **Weighted-F1** averages the F1 scores by class size, so it is closer to what happens on a random test image.
- **Precision, recall and F1 per class**, with the confusion matrix, show which emotions the model has learned and what it mixes up.
- **Expected calibration error** (ECE, 15 bins) and a reliability diagram show whether the confidence values can be trusted.
- **Bootstrap 95% intervals** (1,000 resamples of the test set) are given for accuracy and macro-F1. A paired bootstrap compares two models on the same images.
- **Full, clean, seen and unseen scores** separate the 491 test images with a training copy from the other 6,575.
- **Robustness** is the change in accuracy and macro-F1, in percentage points, under six kinds of image damage.
- **Latency** is the median and 95th percentile time for each stage, on GPU and CPU.

### 4.3 Compute environment and experiment budget

The notebook ran on an NVIDIA GeForce RTX 5060 (8.5 GB) with PyTorch 2.14.1+cu130 and Python 3.13.5, on a Windows 11 machine with 32 threads. I set the number of epochs when other jobs were using the same GPU and training was several times slower, and I kept that budget for the final run: 15 epochs for the CNN, 6 for the CNN without augmentation, 4 for MobileNet with a frozen backbone and 6 for the fine-tuned MobileNet. Other programs were open during the final run. Epochs 6 and 7 of the CNN took 91 and 130 seconds, against 14 to 26 seconds for the others.

I also timed ResNet18 as a possible transfer backbone. A version with a stride-1 first layer took 39 seconds per epoch at 64×64 and 86 seconds at 96×96 on an idle GPU, and more than two minutes when three jobs shared the GPU. MobileNetV3-Small needs about 30 times fewer operations, so I chose it and left larger backbones for future work.

**Table 5.** Training runs performed in the notebook

| Run | Model / setting | Epochs | Purpose |
|---|---|---|---|
| Majority | Always predict happy | - | Accuracy floor |
| HOG + LinearSVC | 900 HOG features, C chosen on validation | - | Classical baseline |
| DeepFER-CNN | 4-block CNN, 48×48, augmentation, 1,174,439 params | 15 | From-scratch CNN |
| CNN no-aug | Same CNN, plain preprocessing | 6 | Test of augmentation (compared at epoch 6) |
| MobileNet probe | ImageNet backbone frozen, 149,511-param head | 4 | Transfer learning (linear probe) |
| MobileNet fine-tune | Last 5 feature blocks + head, 915,799 trainable params | 6 | Transfer learning (candidate for selection) |
| TTA / ensemble | Flip TTA, and the average of CNN and MobileNet | - | Gains at prediction time |

*The full notebook took 17.8 minutes, including the data checks, training, evaluation and speed tests.*

---

## 5. Classical baselines: majority class and HOG + linear SVM

A deep model is only worth using if it beats something simpler, so I started with two baselines.

### 5.1 Majority class

Always predicting *happy*, the largest class, gives 25.8% test accuracy and a macro-F1 of 0.059. The large difference between the two numbers shows why accuracy alone is not enough here.

### 5.2 HOG + linear SVM

A Histogram of Oriented Gradients (HOG) describes the direction of edges in each part of the image. With 9 orientation bins, 8×8 cells and 16×16 blocks moved by 8 pixels, each image gives 900 features. I standardised them and trained a linear support-vector machine. Its regularisation strength C was chosen on the validation split from a small grid (0.001, 0.003). HOG was a standard method before deep learning. It captures local shape around the eyes, brows and mouth, but it cannot learn which combinations belong to an emotion.

**Table 6.** HOG + linear SVM validation grid and test results

| C | Val accuracy | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| 0.001 | 44.3% | 0.344 | 46.5% | 0.366 |
| 0.003 | 44.0% | 0.344 | - | - |

*Selected C = 0.001 by validation macro-F1. Test weighted-F1 is 0.441, and clean-test accuracy is 45.5%.*

![Figure 6. Test confusion matrix of HOG with a linear SVM (counts, with colour showing the share of each row). Cells off the diagonal with at least 10% of a true class are outlined. Happy is recognised best. Fear and sad are weak, and disgust is never predicted correctly.](figures/fig_06_hog_confusion.png)

*Figure 6. Test confusion matrix of HOG with a linear SVM (counts, with colour showing the share of each row). Cells off the diagonal with at least 10% of a true class are outlined. Happy is recognised best. Fear and sad are weak, and disgust is never predicted correctly.*

HOG reaches 46.5% test accuracy and 0.366 macro-F1. The CNN is well above that, with 63.5% and 0.539. HOG is right on 60.5% of the 491 test images that have a copy in training (calculated from its full and clean scores), against 45.5% on the others. A linear model on 900 features can hardly memorise single images, so the copied faces are probably easier. Section 10 comes back to this.

---

## 6. DeepFER-CNN: a convolutional network trained from scratch

### 6.1 Architecture

The network follows the VGG style and is built for 48×48 grayscale faces. It has four blocks. Each block has two convolution layers with batch normalisation and ReLU, then 2×2 max-pooling and dropout. The number of channels grows from 32 to 64, 128 and 256. After four pooling steps the feature maps are 3×3. Global average pooling reduces each map to one number, and a linear layer returns the seven scores. With 1,174,439 parameters the network is small enough to train from scratch on 24,804 images in a few minutes on a GPU.

**Table 7.** DeepFER-CNN architecture (parameters counted from the live model)

| Block | Operation | Output channels | Parameters |
|---|---|---|---|
| Stem | Conv 3×3 (1→32) + BN + ReLU, Conv 3×3 (32→32) + BN + ReLU, MaxPool 2, Dropout2d 0.05 | 32 | 9,632 |
| Block 2 | Conv 3×3 (32→64) + BN + ReLU, Conv 3×3 (64→64) + BN + ReLU, MaxPool 2, Dropout2d 0.08 | 64 | 55,552 |
| Block 3 | Conv 3×3 (64→128) + BN + ReLU, Conv 3×3 (128→128) + BN + ReLU, MaxPool 2, Dropout2d 0.10 | 128 | 221,696 |
| Block 4 | Conv 3×3 (128→256) + BN + ReLU, Conv 3×3 (256→256) + BN + ReLU, MaxPool 2, Dropout2d 0.12 | 256 | 885,760 |
| Head | AdaptiveAvgPool 1×1 → Flatten → Dropout 0.35 → Linear 256→7 | 7 | 1,799 |
| **Total** |  |  | **1,174,439** |

### 6.2 Training recipe

I used AdamW (learning rate 1.5e-3, weight decay 1e-4), cosine annealing over 15 epochs, cross-entropy with label smoothing 0.05, a batch size of 128 and early stopping with patience 5. The checkpoint with the best validation macro-F1 is kept. Validation accuracy rose from 41.6% at epoch 1 to 62.4% at epoch 15, and the best checkpoint was epoch 15. The curve was still rising slightly when the 15 epochs ended, so early stopping did not trigger. There is no sign of overfitting. The last epoch added 0.3 points of validation accuracy, with a learning rate already close to zero, so a longer run would need a new schedule from the start. At the logged mean of 30 seconds per epoch, 60 epochs would take about 30 minutes on this GPU. I did not make that run. Training accuracy is measured on augmented images, which are harder, and this is why it is close to the validation accuracy. The run took 444 seconds.

![Figure 7. DeepFER-CNN training curves. With flip TTA, validation accuracy is 62.3% and macro-F1 0.515 at epoch 15. The validation loss is flat over the last epochs, with no sign of overfitting.](figures/fig_07_cnn_curves.png)

*Figure 7. DeepFER-CNN training curves. With flip TTA, validation accuracy is 62.3% and macro-F1 0.515 at epoch 15. The validation loss is flat over the last epochs, with no sign of overfitting.*

### 6.3 Augmentation ablation

To test augmentation, I trained the same network for 6 epochs with plain preprocessing (no flips, rotations, brightness changes or erasing) and compared it with the main run at epoch 6. The plain version was ahead: 59.9% validation accuracy against 57.2%, macro-F1 0.495 against 0.458, and weighted-F1 0.586 against 0.548. Augmentation made the start of training slower. The comparison is not perfect, because the learning rate followed a 6-epoch schedule in one run and a 15-epoch schedule in the other. The plain run was still improving at its last epoch and was never trained for 15 epochs. So I cannot say that augmentation is harmful, only that this test does not show a benefit. I kept the augmented CNN as the main model because it reaches 62.3% by epoch 15 and augmentation is a common way to limit overfitting on small image datasets. Longer runs with several seeds would be needed to settle the question.

![Figure 8. Effect of augmentation. Left: validation accuracy by epoch with augmentation (15 epochs) and without (6 epochs). The dotted line marks the comparison point. Right: validation scores at epoch 6.](figures/fig_08_cnn_aug_ablation.png)

*Figure 8. Effect of augmentation. Left: validation accuracy by epoch with augmentation (15 epochs) and without (6 epochs). The dotted line marks the comparison point. Right: validation scores at epoch 6.*

> **Result of this section**
>
> The CNN has 62.3% validation accuracy and 63.5% test accuracy. It beat the fine-tuned MobileNet on validation macro-F1 and is therefore the selected model.
>

---

## 7. Transfer learning with MobileNetV3-Small

### 7.1 Why transfer, and why MobileNetV3-Small

FER2013 has about 25,000 training images, which is not much for learning general visual features from random weights. A network pretrained on ImageNet-1K already has filters for edges, corners, textures and object parts. Fine-tuning such a network often converges faster than training from scratch, so I tested it here.

I chose MobileNetV3-Small with ImageNet-1K weights. After its 1000-class head is replaced with a new 149,511-parameter head for seven classes, it has 1,076,519 parameters, and it needs about 0.06 GFLOPs at 224×224. There were two reasons. The brief asks for real-time recognition, and fine-tuning ResNet18 was expensive on a shared GPU (Section 4.3). A larger backbone might be more accurate, but I did not test one.

### 7.2 Adaptation

The grayscale face is copied to three channels, enlarged to 96×96 and normalised with the ImageNet statistics. The original head, `Linear(576→1024) → Hardswish → Dropout → Linear(1024→1000)`, is replaced by `Linear(576→256) → Hardswish → Dropout(0.3) → Linear(256→7)`. I compared two ways to train it:

1. **Frozen backbone (linear probe, 4 epochs).** Only the new head with 149,511 parameters is trained (AdamW, learning rate 1e-3). This shows how useful the ImageNet features are for expressions without any adaptation. Validation accuracy is 40.0% and macro-F1 0.313.
2. **Partial fine-tuning (6 epochs).** The last five feature blocks (`features[8:13]`) and the head are trained, 915,799 parameters in total. The learning rate is 1e-3 for the head and 1.5e-4 for the backbone, with cosine annealing, label smoothing 0.05 and batch size 128. The earlier blocks stay frozen. Validation accuracy is 52.4% and macro-F1 0.432. The best epoch was 6, and the run took 124 seconds.

Adapting the pretrained features to faces was worth 12.4 points of validation accuracy and 11.9 points of macro-F1. Neither version reaches the CNN trained from scratch (63.5% test accuracy). The fine-tuned model was still improving at epoch 6, so this says something about a short budget and not about pretraining in general. The next things to try are 12 to 20 epochs and a lower backbone learning rate with warm-up.

![Figure 9. MobileNetV3-Small with a frozen backbone (dashed) and with partial fine-tuning. Training the last five blocks raises validation accuracy and macro-F1 well above the frozen version.](figures/fig_09_transfer_curves.png)

*Figure 9. MobileNetV3-Small with a frozen backbone (dashed) and with partial fine-tuning. Training the last five blocks raises validation accuracy and macro-F1 well above the frozen version.*

**Table 8.** Transfer-learning configurations and results

| Configuration | Trainable params | Epochs | Val accuracy | Val macro-F1 | Best epoch |
|---|---|---|---|---|---|
| Linear probe (backbone frozen) | 149,511 | 4 | 40.0% | 0.313 | 4 |
| Partial fine-tune (features[8:13] + head) | 915,799 | 6 | 52.4% | 0.432 | 6 |

*Validation scores with flip TTA. The original network has 2.54 M parameters. With the new head it has 1,076,519, of which 149,511 (probe) or 915,799 (fine-tuning) are trained.*

---

## 8. Test results, model selection, TTA and ensemble

### 8.1 How the model was selected

I fixed the rule before looking at the test set. The candidates are DeepFER-CNN and the fine-tuned MobileNetV3-Small, and the one with the better validation macro-F1 (with flip TTA) is selected. The frozen MobileNet and the CNN without augmentation are there for comparison only. All models are then scored on the test set in the same way. The test set was not used to choose epochs, thresholds or architectures.

On validation, DeepFER-CNN + augmentation has a macro-F1 of 0.515, against 0.432 for the other candidate, so it was selected. It has 1,174,439 parameters, all of them trained, and its best epoch was 15.

**Table 9.** Model comparison on validation, the full test (7,066 images) and the clean test (6,575)

| Model | Params | Val acc | Val macro-F1 | Test acc | Test macro-F1 | Clean acc |
|---|---|---|---|---|---|---|
| Majority | 0 | 25.6% | 0.058 | 25.8% | 0.059 | 26.8% |
| HOG+SVM | 6.3k | 44.3% | 0.344 | 46.5% | 0.366 | 45.5% |
| CNN no-aug | 1.17M | 59.9% | 0.495 | 60.6% | 0.495 | 59.8% |
| DeepFER-CNN | 1.17M | 62.3% | 0.515 | 63.5% | 0.539 | 62.7% |
| MobileNet probe | 149.5k / 1.08M | 40.0% | 0.313 | 39.3% | 0.306 | 39.1% |
| MobileNet FT | 915.8k / 1.08M | 52.4% | 0.432 | 53.4% | 0.448 | 52.8% |
| Ensemble | 2.25M total | 61.5% | 0.505 | 62.6% | 0.531 | 61.8% |

*The neural models use flip TTA. 'Clean acc' leaves out the 491 test images that have an exact copy in the training split. The ensemble is shown for comparison and is not the selected model.*

![Figure 10. Model comparison on validation and test. The CNN trained from scratch leads on accuracy (63.5%) and macro-F1 (0.539). MobileNetV3-Small reaches 53.4% after six epochs of fine-tuning and 39.3% with a frozen backbone. The ensemble (62.6%) does not beat the CNN. The chart labels were rounded twice, so two of them are 0.1 lower than in the table (62.5 and 53.8).](figures/fig_10_model_comparison.png)

*Figure 10. Model comparison on validation and test. The CNN trained from scratch leads on accuracy (63.5%) and macro-F1 (0.539). MobileNetV3-Small reaches 53.4% after six epochs of fine-tuning and 39.3% with a frozen backbone. The ensemble (62.6%) does not beat the CNN. The chart labels were rounded twice, so two of them are 0.1 lower than in the table (62.5 and 53.8).*

### 8.2 Main result

On the 7,066 test images the selected model reaches 63.5% accuracy and 0.539 macro-F1. The 95% bootstrap intervals are 62.4% to 64.6% for accuracy and 0.523 to 0.553 for macro-F1. Weighted-F1 is 0.623. It is higher than macro-F1 because the large *happy* class is recognised well and the small *disgust* class is not.

A paired bootstrap on the same test images puts the lead over HOG at 17.0 points (15.9 to 18.2), and the CNN was better in all 1,000 resamples. The CNN is also 10.2 points above the fine-tuned MobileNetV3-Small and 24.2 points above the version with a frozen backbone.

### 8.3 Test-time augmentation and the ensemble

I tried two techniques that change the prediction step and leave the trained weights alone. Flip TTA scores each image twice, once as it is and once mirrored, and averages the two results. This doubles the work per face. The ensemble averages the TTA results of DeepFER-CNN and the fine-tuned MobileNetV3-Small, which means four passes per face.

**Table 10.** Effect of test-time augmentation and of the ensemble

| Configuration | Val acc | Test acc | Test macro-F1 | Clean acc | Clean macro-F1 |
|---|---|---|---|---|---|
| DeepFER-CNN: no TTA | 62.4% | 63.1% | 0.536 | 62.3% | 0.511 |
| DeepFER-CNN: flip TTA | 62.3% | 63.5% | 0.539 | 62.7% | 0.512 |
| MobileNetV3-Small: no TTA | 51.9% | 52.5% | 0.441 | 51.9% | 0.424 |
| MobileNetV3-Small: flip TTA | 52.4% | 53.4% | 0.448 | 52.8% | 0.432 |
| Ensemble (CNN + MobileNet): TTA | 61.5% | 62.6% | 0.531 | 61.8% | 0.511 |

![Figure 11. Effect of flip TTA and of the ensemble on the full and the clean test. TTA changes test accuracy by +0.5 points for the CNN and +0.9 for MobileNet. The ensemble (62.6%) stays below the CNN.](figures/fig_20_tta_ensemble.png)

*Figure 11. Effect of flip TTA and of the ensemble on the full and the clean test. TTA changes test accuracy by +0.5 points for the CNN and +0.9 for MobileNet. The ensemble (62.6%) stays below the CNN.*

Flip TTA raises the test accuracy of DeepFER-CNN from 63.1% to 63.5% and that of MobileNetV3-Small from 52.5% to 53.4%. Macro-F1 goes from 0.536 to 0.539 and from 0.441 to 0.448. On validation, however, the CNN's accuracy goes from 62.4% to 62.3% and its macro-F1 from 0.523 to 0.515, so the effect is small and not always positive. I kept TTA because the rule was fixed before the test was scored.

The ensemble reaches 62.6% accuracy and 0.531 macro-F1, which is 1.0 points of accuracy below the CNN. The paired bootstrap gives a difference of -1.0 points (-1.6 to -0.4), and the ensemble was better in only 0.2% of the resamples. Averaging with a weaker model pulls the CNN down, so I did not select the ensemble.

> **How to read these numbers**
>
> - The full-test score (63.5%) includes 491 images that also exist in the training split. It can be compared with other work on this same split of 28,821 and 7,066 images, but not directly with papers that use the original FER2013 split (Section 2.1).
> - The clean-test score (62.7%) is the better estimate for new faces.
> - Both are estimates on a small and noisy set of web images. Results on real camera images may be different.

---

## 9. Error analysis: per-class metrics, confusion, calibration and misclassifications

One accuracy number does not show where the model fails. This section looks at the test predictions in more detail.

### 9.1 Per-class performance

**Table 11.** Per-class test metrics: DeepFER-CNN + augmentation (n = 7,066)

| Emotion | Precision | Recall | F1 | Support | Share |
|---|---|---|---|---|---|
| angry | 0.541 | 0.518 | 0.529 | 960 | 13.6% |
| disgust | 1.000 | 0.063 | 0.119 | 111 | 1.6% |
| fear | 0.543 | 0.311 | 0.396 | 1,018 | 14.4% |
| happy | 0.826 | 0.888 | 0.856 | 1,825 | 25.8% |
| neutral | 0.532 | 0.696 | 0.603 | 1,216 | 17.2% |
| sad | 0.494 | 0.513 | 0.503 | 1,139 | 16.1% |
| surprise | 0.752 | 0.777 | 0.764 | 797 | 11.3% |
| **Macro avg** | 0.670 | 0.538 | 0.539 | **7,066** | **100.0%** |

![Figure 12. Precision, recall and F1 per class, with the number of test images above each group. Happy is the strongest class (F1 0.856) and disgust the weakest (F1 0.119, recall 0.063).](figures/fig_12_per_class_metrics.png)

*Figure 12. Precision, recall and F1 per class, with the number of test images above each group. Happy is the strongest class (F1 0.856) and disgust the weakest (F1 0.119, recall 0.063).*

*Happy* is the strongest class, with an F1 of 0.856 and a recall of 0.888. A smile is easy to see even at this size, and the class has the most training images. *Disgust* is the weakest (F1 0.119, recall 0.063). The model finds only 7 of 111 disgust faces, and all of them have a copy in the training split (Section 10). It is right every time it answers *disgust*, but it almost never gives that answer.

### 9.2 Confusion structure

**Table 12.** Top-10 confusions on test

| True | Predicted | Images | % of true class |
|---|---|---|---|
| sad | neutral | 307 | 27.0% |
| fear | sad | 231 | 22.7% |
| angry | neutral | 168 | 17.5% |
| fear | neutral | 154 | 15.1% |
| angry | sad | 153 | 15.9% |
| fear | angry | 149 | 14.6% |
| neutral | sad | 143 | 11.8% |
| neutral | happy | 111 | 9.1% |
| fear | surprise | 106 | 10.4% |
| sad | angry | 97 | 8.5% |

![Figure 13. Test confusion matrix of the selected model: counts, coloured by the share of each row (left), and recall by row (right). Cells off the diagonal with at least 10% of a true class are outlined. The largest confusions are sad read as neutral, fear as sad and angry as neutral.](figures/fig_11_confusion_matrix.png)

*Figure 13. Test confusion matrix of the selected model: counts, coloured by the share of each row (left), and recall by row (right). Cells off the diagonal with at least 10% of a true class are outlined. The largest confusions are sad read as neutral, fear as sad and angry as neutral.*

The largest confusion is *sad* read as *neutral*, with 307 images or 27.0% of all true sad faces. The next ones are fear as sad (231), angry as neutral (168), fear as neutral (154), angry as sad (153). These are expressions with small differences around the brows, eyes and mouth, and at 48 pixels much of that detail is lost. A person looking at one tiny, grainy face could make the same mistakes. The confusion does not go equally in both directions: 307 sad faces are called neutral, while 143 neutral faces are called sad.

### 9.3 Calibration

An application that acts only on confident predictions needs confidence values it can trust. The expected calibration error (ECE) is 0.015, which is low, so confidence and accuracy are close to each other. In the bins with a mean confidence of 0.70 or more, accuracy averages 86.7% and confidence 85.1%, so the model is slightly under-confident there. The lowest bin with at least 20 images has a mean confidence of 27.3% and an accuracy of 28.2%. Across the whole test set the mean confidence is 62.5%. Predictions with a confidence of 0.80 or more are right 93.6% of the time and cover 28.6% of the images.

![Figure 14. Calibration. Left: reliability diagram with ten bins (ECE 0.015, computed with 15 bins). Right: confidence of correct and incorrect predictions. Most errors have lower confidence.](figures/fig_13_calibration.png)

*Figure 14. Calibration. Left: reliability diagram with ten bins (ECE 0.015, computed with 15 bins). Right: confidence of correct and incorrect predictions. Most errors have lower confidence.*

In practice this means that the confidence can be used to rank predictions and to leave the uncertain ones to a person. For any use with consequences, the calibration would have to be repeated on the people the system is meant for, for example with temperature scaling.

### 9.4 Misclassified examples

The next figure shows 16 test images that the model got wrong. I chose mostly errors with high confidence and made sure that every true class appears. Some faces are ambiguous, such as *sad* faces that look neutral. Others look mislabelled, which agrees with the conflicting labels from the duplicate check. Errors of that kind limit the accuracy that any model can reach on FER2013. The rest are plain mistakes of the model.

![Figure 15. Test images that the model got wrong, with the true label, the prediction and its confidence.](figures/fig_14_misclassified_grid.png)

*Figure 15. Test images that the model got wrong, with the true label, the prediction and its confidence.*

*The 16 examples are listed in `reports/results/misclassified_examples.csv`.*

---

## 10. Full test and clean test: the effect of copied images

Section 2 showed that 542 of the 7,066 test images (7.7%) have an exact copy in the training pool. After the 90/10 split, 491 of these copies are in the part used for training. I call those test images 'seen' and the other 6,575 'unseen' or 'clean'. A model could get the seen images right by remembering them, so I measured the two groups separately. The clean score is the one to expect for new faces.

**Table 13.** Accuracy on the full test, the clean test (6,575 images) and the seen images (491)

| Model | Full acc | Clean acc | Full macro-F1 | Clean macro-F1 | Seen acc | Seen − unseen |
|---|---|---|---|---|---|---|
| DeepFER-CNN | 63.5% | 62.7% | 0.539 | 0.512 | 74.9% | +12.3 pp |
| MobileNetV3-Small FT | 53.4% | 52.8% | 0.448 | 0.432 | 61.5% | +8.7 pp |
| Ensemble | 62.6% | 61.8% | 0.531 | 0.511 | 72.9% | +11.1 pp |

*The clean test has 6,575 images without an exact MD5 copy in the training split. Of the 542 copies in the training pool, 491 are in the training split and 51 in validation.*

![Figure 16. Effect of copied images. Left: accuracy on the full, clean, seen and unseen images for the selected model and the ensemble. Right: accuracy by emotion on seen and unseen images, with the number of images above each pair.](figures/fig_15_leakage_impact.png)

*Figure 16. Effect of copied images. Left: accuracy on the full, clean, seen and unseen images for the selected model and the ensemble. Right: accuracy by emotion on seen and unseen images, with the number of images above each pair.*

The CNN is right on 74.9% of the 491 seen images and on 62.7% of the 6,575 unseen ones, a gap of 12.3 percentage points. The effect on the overall score is small, because few images are affected. Accuracy is 0.9 points higher on the full test than on the clean test. Macro-F1 differs more, 0.539 against 0.512, because the copies are concentrated in *surprise* and *disgust*.

Seen images score higher for every emotion (Figure 16b). *Disgust* is the extreme case. The model finds 7 of the 24 disgust faces that have a training copy and none of the 87 others. For new disgust faces the model is therefore of no use.

**Comparison with HOG.** The HOG model has an even larger gap. It is right on 60.5% of the seen images and 45.5% of the unseen ones, 15.0 points apart (calculated from its full and clean scores). A linear model on 900 features can hardly memorise single images, so the copied faces seem to be easier. The CNN's gap is not proof of memorisation, and I cannot separate the two effects.

**Limits of the clean test.** Only byte-identical copies are removed, so near-duplicates may remain. In addition, 51 clean-test images have a copy in the validation split. That split was used for early stopping and model selection, but never for fitting weights. Published FER2013 scores may be affected by duplicates too.

---

## 11. Robustness: lighting, noise, blur, resolution and compression

Real cameras do not always deliver clean images. I took a stratified sample of 2,000 test images (seed 42), damaged them in six ways and scored the same model on them without retraining. Flip TTA was used as before.

**Table 14.** Robustness of DeepFER-CNN + augmentation on a stratified 2,000-image test sample (no retraining)

| Perturbation | Transformation | Accuracy | Macro-F1 | Δ accuracy | Δ macro-F1 |
|---|---|---|---|---|---|
| clean | No perturbation (baseline) | 63.6% | 0.537 | +0.0 pp | +0.0 pp |
| dark | Brightness ×0.45 | 61.6% | 0.493 | -2.0 pp | -4.4 pp |
| bright | Brightness ×1.35 + 35 | 60.2% | 0.485 | -3.4 pp | -5.2 pp |
| noise | Additive Gaussian noise σ = 20 | 43.4% | 0.359 | -20.2 pp | -17.8 pp |
| blur | Gaussian blur 5×5, σ = 1.2 | 51.4% | 0.396 | -12.2 pp | -14.1 pp |
| lowres | Downsample to 24×24, upsample to 48×48 | 54.9% | 0.435 | -8.8 pp | -10.2 pp |
| jpeg | JPEG quality 12 | 53.1% | 0.449 | -10.5 pp | -8.8 pp |

*The damage is applied to the cropped 48×48 faces. 'Clean' is the result on the same 2,000 images without damage.*

![Figure 17. Accuracy and macro-F1 for each kind of damage, compared with the undamaged sample. Noise, blur and JPEG cost most. Bright and dark images cost least.](figures/fig_16_robustness.png)

*Figure 17. Accuracy and macro-F1 for each kind of damage, compared with the undamaged sample. Noise, blur and JPEG cost most. Bright and dark images cost least.*

Noise is the worst case. It costs 20.2 points of accuracy and 17.8 points of macro-F1. Blur costs 12.2 points of accuracy and strong JPEG compression 10.5. Low resolution also hurts. All of these remove or cover fine detail, and a small face image has little of it. Changes of exposure are tolerated much better: dark images cost 2.0 points and bright ones 3.4. Brightness augmentation during training may be part of the reason, but I did not test that separately.

These are artificial tests on cropped faces. Real footage adds motion blur, head turns, covered faces, backgrounds and errors of the face detector. The results still show what to do next: add noise, blur and JPEG compression to the training augmentation, and then test on real webcam images.

---

## 12. Interpretability with Grad-CAM

Grad-CAM shows which part of an image raised the score of the predicted class most. It takes the feature maps of the last convolution layer, weights each one by the gradient of the class score, adds them up and keeps the positive part. The result is drawn over the face as a heat map, where red marks the most important area.

I computed it for eight test images: 4 correct predictions (happy, neutral, surprise, sad) and 4 errors with high confidence (fear, sad, angry, disgust). In these examples the red area covers mainly the nose and mouth. Eyes and eyebrows are mostly outside it, although a person would use them too. Background, hair and image borders stay blue. The maps of the wrong predictions look much like those of the correct ones, so a sensible map does not mean a correct answer.

![Figure 18. Grad-CAM for four correct predictions (top two rows) and four confident errors (bottom two rows). Each face is shown next to its heat map.](figures/fig_17_gradcam.png)

*Figure 18. Grad-CAM for four correct predictions (top two rows) and four confident errors (bottom two rows). Each face is shown next to its heat map.*

**Limits.** The last feature map has only 3×3 cells and is enlarged for display, so the map shows a broad region and no fine detail. It shows where the model looked. It does not explain why the class is right or wrong. Eight images are also a small sample. What they support is that, in these cases, the network used the face and not the background.

*The eight examples are listed in `reports/results/gradcam_examples.csv`.*

---

## 13. Real-time system design and application demo

### 13.1 Pipeline design

FER2013 images are already cropped to the face. A real application receives a photo or a webcam frame in which the face can be anywhere, small or at an angle. The pipeline therefore has three stages:

1. **Find the face.** OpenCV's Haar cascade for frontal faces (`haarcascade_frontalface_default.xml`) is included with OpenCV and runs quickly on a CPU. It is an old method. It misses faces in profile and sometimes marks something that is not a face.
2. **Crop and prepare.** Each face is cut out as a square with an 18% margin and goes through the same resizing and normalisation as the validation images.
3. **Classify.** The selected model scores the face with flip TTA and returns the seven probabilities, the two most likely emotions and the time taken.

The notebook, the command-line tool, the web page and the webcam script all use the same class, `EmotionRecognizer` in `src/deepfer/infer.py`, so the preprocessing is the same everywhere.

### 13.2 Demo scenes

**Real photo.** `data/demo/astronaut.png` is a public-domain NASA portrait of Eileen Collins (512×512, from the scikit-image sample data). The detector found 1 face, and the model answered *happy* with a confidence of 0.962. The second choice was *neutral* at 0.021. One photo only shows that the pipeline works. It says nothing about accuracy.

**Scene with three faces.** I pasted three FER2013 test faces (happy, angry, surprise) on a 640×360 background. The detector returned 3 boxes, and each face was classified on its own: *surprise* (0.672), *happy* (0.964), *sad* (0.449). The angry face was read as sad, with low confidence. This scene is artificial, and performance on real group photos is unknown.

![Figure 19. Detection, cropping and classification on a public-domain portrait (left) and on a scene built from three FER2013 test images (right). The boxes show the detected faces with the predicted label and confidence.](figures/fig_18_pipeline_demo.png)

*Figure 19. Detection, cropping and classification on a public-domain portrait (left) and on a scene built from three FER2013 test images (right). The boxes show the detected faces with the predicted label and confidence.*

**Table 15.** Demo pipeline predictions

| Scene | Face | Box (x, y, w, h) | Prediction | Confidence | Runner-up |
|---|---|---|---|---|---|
| Astronaut (real photo) | 1 | (177, 66, 95, 95) | happy | 0.962 | neutral (0.021) |
| Scene with three faces | 1 | (449, 100, 150, 150) | surprise | 0.672 | fear |
| Scene with three faces | 2 | (49, 91, 139, 139) | happy | 0.964 | surprise |
| Scene with three faces | 3 | (280, 99, 116, 116) | sad | 0.449 | angry |

*Both images are pipeline tests and not benchmarks.*

### 13.3 Application interfaces

- **Command line.** `python scripts/predict_example.py data/demo/astronaut.png --detect-face` scores one image. The script also accepts a folder of face crops and prints the three most likely emotions, all probabilities and the time.
- **Local web page.** `python scripts/serve_demo.py` starts a small server at `http://127.0.0.1:7861/`, written with Python's own `http.server`. The user uploads an image and sees every detected face in a labelled box. The bars show the probabilities for the largest face. Large photos are searched at two reduced sizes, and only faces found at both are kept, because at full size the detector sometimes marked clothing as a face. Sideways phone photos are turned upright. Uploads are limited to 20 MB, are processed in memory and are not stored.
- **Webcam.** `python scripts/realtime_webcam.py` reads a camera, labels the faces and shows the frame rate. It can skip frames (`--skip`) and smooth the probabilities over time (`--smooth`). I have not run this script, because it needs a camera. It uses the same detector and model as the tested parts.

### 13.4 Latency and throughput

I measured the time on my machine, with the NVIDIA GeForce RTX 5060 and with 8 CPU threads. Each stage was warmed up first and then timed many times. The table gives the median and the 95th percentile. Other programs were open, so another machine or another day will give somewhat different values.

**Table 16.** Time per stage (DeepFER-CNN + augmentation, flip TTA, 512×512 photo)

| Stage | GPU median | GPU p95 | CPU median | CPU p95 |
|---|---|---|---|---|
| preprocess (PIL -> tensor) | 0.3 ms | 0.3 ms | 0.3 ms | 0.3 ms |
| face detection (Haar cascade) | 10.6 ms | 11.6 ms | 10.9 ms | 11.5 ms |
| model forward (batch=1) | 0.8 ms | 0.9 ms | 1.0 ms | 1.2 ms |
| model forward (batch=8) | 0.7 ms | 0.8 ms | 2.3 ms | 2.7 ms |
| model forward (batch=32) | 0.9 ms | 1.0 ms | 7.2 ms | 10.7 ms |
| end-to-end predict_pil (detect + TTA) | 12.9 ms | 13.7 ms | 15.1 ms | 16.5 ms |

*Batch rows give the time for the whole batch in one forward pass. The last row is the complete request for one face: detection, cropping, preprocessing and two forward passes.*

![Figure 20. Speed. Left: time per stage on the GPU for a 512×512 photo. Right: model time per image for different batch sizes on GPU and CPU (log scale).](figures/fig_19_latency.png)

*Figure 20. Speed. Left: time per stage on the GPU for a 512×512 photo. Right: model time per image for different batch sizes on GPU and CPU (log scale).*

One face takes 12.9 ms on the GPU, about 77 frames per second, and 15.1 ms on 8 CPU threads, about 66.4 FPS. A single model pass needs only 0.76 ms on the GPU and 1.0 ms on the CPU. Face detection takes 10.6 and 10.9 ms, which is most of the total. The detector runs on the CPU in both cases, and this is why the two totals are so close. The GPU helps with batches: with 32 faces per batch it scores about 34,800 faces per second, against about 4,100 on the CPU.

A webcam with 30 frames per second leaves 33 ms per frame, so both versions are fast enough for one face on this machine. On slower hardware, `--skip 2` would classify fewer frames and `--smooth 0.6` would reduce flicker. Running everything on the user's own device also means that no face image has to be sent to a server.

> **What was tested**
>
> The recogniser, face detector, command-line tool, web server and timings were run. The webcam script was not. I also did not measure performance on real group photos, faces in profile, covered faces or motion.
>

---

## 14. Ethical considerations and limitations

### 14.1 What the model actually predicts

The model predicts a posed facial expression. That is not the same as an emotion. People smile when they are nervous and hide it when they are sad, and expressions differ between cultures, ages and situations. The labels in FER2013 are what annotators saw in web images. 'Emotion' is a convenient short word for the output, but an application should not treat it as a measurement of how someone feels.

### 14.2 Limitations

- **Small benchmark.** FER2013 has 35,887 grayscale web images of 48×48 pixels. The accuracy is an estimate on this data and may be different on real camera images.
- **Copied images.** 7.7% of the test images have an exact copy in the training pool. The clean-test score is the one to use for new faces. The full-test score is 0.9 points higher.
- **Moderate accuracy.** A small CNN trained on about 25,000 images is not state of the art. It reaches 63.5%. Published results on the original FER2013 split go up to the low or mid 70s with large ensembles, face alignment and extra data.
- **No fairness check.** FER2013 has no labels for age, gender, ethnicity or identity. The model may work better for some groups than for others, and I cannot measure that with this data.
- **Basic face detection.** The Haar cascade finds frontal faces only. It can miss small or covered faces and can mark things that are not faces. With looser settings it drew a second box on the astronaut photo. A newer detector such as YuNet, RetinaFace or MediaPipe could replace it.
- **Artificial robustness tests.** The damage was applied to cropped faces. Real lighting, motion, poses and backgrounds are harder. Attacks designed to fool the model were not tested.
- **Calibration may not transfer.** The ECE of 0.015 holds for this test set. Another population would need its own check.
- **One seed.** The reported results come from one run with seed 42, without cross-validation. The bootstrap intervals cover the choice of test images and not the variation between training runs. All models were trained four times with the same seed and settings. Test accuracy was 63.1%, 63.9% and 63.4% in the earlier runs and 63.5% in the last one, which is the one reported here. The later runs were made to correct labels, chart titles and punctuation, not to improve the score.
- **Short training.** The CNN had 15 epochs, the fine-tuned MobileNet 6 and the frozen one 4, and the validation macro-F1 of all three was still rising at the last epoch. At the logged pace, 60 epochs would take about 30 minutes for the CNN and 21 minutes for MobileNet. That is the first experiment I would add. Larger backbones, face alignment and a class-balanced loss could help too.
- **Local prototype.** The system was not deployed to real users and no user feedback was collected, so that part of the brief is still open. The web page has no login and is meant for local use. There is no monitoring and no automatic retraining.

### 14.3 Conditions for any real use

Before a system like this is used with real people, I think these conditions are the minimum:

1. **Consent.** People know that their face is analysed, why and for how long, and they have agreed to it.
2. **No decisions about people.** The output is not used for hiring, credit, policing, education, insurance or health. The error rates are high, and differences between groups are unknown.
3. **Low-stakes use only.** The closer the use is to the benchmark (short, voluntary, face to the camera, good light), the more the measured results apply. Surveillance and profiling are excluded.
4. **Privacy.** Images are processed on the device or in memory and are not stored by default.
5. **Information and choice.** Users are told that the result is an estimate, and they can opt out or correct it.
6. **Test on the people concerned.** Accuracy, macro-F1 and calibration are measured for the relevant groups, and differences are published.
7. **Consider asking instead.** In many cases it is better to ask people how they feel than to guess from a photo.

> The classifier describes a visible expression. It does not show what a person thinks or feels, and it should never be the only basis for a decision about them.

---

## 15. Conclusion and future work

### 15.1 Results

The CNN trained from scratch is the selected model. It reaches 63.5% accuracy and 0.539 macro-F1 on the test set, compared with 46.5% for HOG with a linear SVM and 25.8% for always answering *happy*. MobileNetV3-Small reached 53.4% after six epochs of fine-tuning and 39.3% with a frozen backbone. Averaging the two models gave 62.6%, slightly less than the CNN alone. The complete pipeline takes 12.9 ms per face on the GPU and 15 ms on the CPU, and can be used from the command line, a local web page or a webcam script.

The duplicate check changed how I read these numbers. The dataset has 1,853 redundant copies, and 7.7% of the test images also exist in the training pool. Without them, the scores are 62.7% accuracy and 0.512 macro-F1. The confidence values are well calibrated on this test set (ECE 0.015). The model is sensitive to noise, which costs 20.2 points, and to blur, which costs 12.2. It recognises *happy* and *surprise* well, *fear* poorly and new *disgust* faces not at all.

### 15.2 What I learned

- **Check the data first.** Comparing file hashes took little time and changed the meaning of every score that followed.
- **Transfer learning needs adaptation and time.** With a frozen backbone MobileNet reached 39.3%, with six epochs of fine-tuning 53.4%, and the small CNN 63.5%. At this budget the simpler network won.
- **One score is not enough.** The failure on *disgust* appears only in the per-class results, and the effect of the copies only when seen and unseen images are separated.
- **Some ideas did not work.** The CNN without augmentation was ahead at six epochs, and the ensemble did not beat the single CNN. Flip TTA changed test accuracy by only +0.5 points for the CNN and +0.9 for MobileNet.
- **A heat map is a check and not a proof.** Grad-CAM showed the nose and mouth area for correct and wrong predictions alike.
- **Measure the whole system.** The pipeline runs at more than 60 FPS on both GPU and CPU, and the slowest part turned out to be the face detector and not the network.

### 15.3 Future work

1. **Longer training**: a new 60-epoch run of the CNN, and 12 to 20 epochs of fine-tuning for MobileNetV3-Small with a lower backbone learning rate and warm-up. ResNet18 or EfficientNet at 96×96 could be compared as well.
2. **Data**: test on other datasets such as AffectNet or RAF-DB, collect more *disgust* images, correct wrong labels with a second annotator, and remove near-duplicates.
3. **Model**: align the face before classification, try a class-balanced or focal loss for *disgust* (recall 6.3%) and *fear*, and train with several seeds.
4. **Robustness**: add noise, blur and JPEG compression to the augmentation, and test on real webcam images with a newer face detector.
5. **Uncertain cases**: reject images without a face and let the system answer 'not sure' below a confidence threshold.
6. **Deployment**: export the model to ONNX, reduce its size for small devices, and add tracking between frames, a login and monitoring. Before any real use, compare the results between demographic groups.

---

## Appendix A: How to reproduce the results, and file map

### A.1 How to reproduce

```text
git clone https://github.com/miteshchvm/deepfer-emotion-recognition.git
cd deepfer-emotion-recognition
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# demo with the saved model (no dataset needed)
python scripts/predict_example.py data/demo/astronaut.png --detect-face
python scripts/serve_demo.py       # http://127.0.0.1:7861/

# full notebook: needs the images in data/fer2013/
python scripts/build_notebook.py
```

The results were produced with Python 3.13.5 and PyTorch 2.14.1+cu130 on Windows 11. For the GPU build, replace `cpu` with `cu130` in the PyTorch line. All tested versions are in `requirements.txt`. The images are not part of the repository, and `data/README.md` explains where to get them. A full run of the notebook took 17.8 minutes on my machine. It trains all models again and overwrites the saved results.

### A.2 File map

**Table 17.** Key files and directories

| Path | Contents |
|---|---|
| `notebooks/DeepFER_Facial_Emotion_Recognition.ipynb` | The executed notebook with all analysis steps |
| `src/deepfer/` | Python package: data loading and checks, models, training, metrics, Grad-CAM, face detection, prediction and the web page |
| `models/` | `best_model.pt`, `deepfer_cnn.pt`, `cnn_noaug.pt`, `mobilenet_finetune.pt`, `mobilenet_probe.pt`, `model_metadata.json`, `results.json`, `test_predictions.csv` |
| `reports/` | This report (`.md`, `.docx`, `.pdf`), `figures/` (20 PNG files) and `results/` (CSV and JSON tables) |
| `scripts/` | `build_notebook.py` with its cell files, `predict_example.py`, `serve_demo.py`, `realtime_webcam.py` |
| `data/` | `README.md` with source, checksum and folder layout, and `demo/` with the demo images. The FER2013 images go into `fer2013/` |
| `slides/` | `DeepFER_Slides.pptx` and `.pdf` (20 slides) |

### A.3 How the results were checked

The accuracy on the full and the clean test was recalculated from `models/test_predictions.csv` and agrees with the reported values. The saved model gives the same predictions for the demo images as in the notebook, and the web page was tested with several uploads, including large and sideways photos.

### A.4 Saved model and how to use it

`models/best_model.pt` holds the weights of the selected model with its settings (architecture, image size, class names, best epoch). It can be loaded with `deepfer.infer.EmotionRecognizer.from_checkpoint('models/best_model.pt')`, or used through `scripts/predict_example.py`. The checkpoints of the other models are included too. `models/model_metadata.json` is the model card with intended use, limits and metrics.

---

## Appendix B: Data provenance, licence and references

### B.1 Data source and licence

**Source used.** Google Drive file linked in the AlmaBetter Module 11 project brief (Project ID 99), file ID `1WxFwPgUTPHAIgXHVuPntH9pXQGiKda6F`, downloaded on 21 December 2026. The archive has 126,358,582 bytes. Its SHA-256 and the class counts are in `data/README.md`.

**Origin and licence.** FER2013 was introduced at the ICML 2013 Workshop on Challenges in Representation Learning (Goodfellow et al., 2013) and distributed through Kaggle as *Challenges in Representation Learning: Facial Expression Recognition Challenge*. The course copy has no explicit licence. I used it for coursework only. The image folder is not published with this project.

**Demo images.** `data/demo/astronaut.png` is the public-domain NASA portrait of Eileen Collins from the scikit-image sample data. `data/demo/group_scene_synthetic.png` is made in the notebook from three FER2013 test images, so it is not published either.

### B.2 References

1. Goodfellow, I. J., Erhan, D., Carrier, P. L., Courville, A., Mirza, M., Hamner, B., Cukierski, W., Tang, Y., Thaler, D., Lee, D.-H., Zhou, Y., Ramaiah, C., Feng, R., Li, R., Wang, X., Athanasakis, D., Shawe-Taylor, J., Milakov, M., Park, J., Ionescu, R., Popescu, M., Grozea, C., Bergstra, J., Xie, J., Romaszko, L., Xu, B., Chuang, J., & Bengio, Y. (2013). *Challenges in Representation Learning: A report on three machine learning contests.* ICML 2013 Workshop; arXiv:1307.0414.
2. Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). *Searching for MobileNetV3.* ICCV 2019; arXiv:1905.02244.
3. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017; arXiv:1610.02391.
4. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR 2009.
5. Viola, P., & Jones, M. (2001). *Rapid Object Detection using a Boosted Cascade of Simple Features.* CVPR 2001. (Basis of OpenCV's Haar cascades.)
6. Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection.* CVPR 2005.
7. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization (AdamW).* ICLR 2019.
8. Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). *Rethinking the Inception Architecture for Computer Vision.* CVPR 2016. (Label smoothing.)
9. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML 2017.
10. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019.

---

## Appendix C: Presentation and interview questions

### C.1 Presentation

The presentation has 20 slides (`slides/DeepFER_Slides.pptx`). It follows the brief: introduction, problem, dataset and preprocessing, architecture, training and error analysis, real-time use, challenges and improvements, and what I learned. Slide 18 is a live demo of the local web page. Presentation video: link to be added.

### C.2 Follow-up interview questions from the brief

**1. Why are CNNs effective for image classification?** The same small filter is applied at every position of the image. The network learns local patterns such as edges, corners and textures, and it needs far fewer weights than a fully connected network on raw pixels. With pooling and several layers, simple patterns are combined into parts of the face and then into expressions.

**2. How does transfer learning help in this project?** The ImageNet network brings general visual features. When I fine-tuned its last blocks on faces, validation accuracy rose from 40.0% (frozen backbone) to 52.4% in six epochs. It still stayed below the CNN trained from scratch (53.4% against 63.5% on the test set). It was still improving, so a longer run is the next experiment.

**3. How would you improve performance in poor lighting conditions?** I would add stronger brightness and gamma changes and low-light noise to the augmentation, normalise the illumination (for example with CLAHE), and collect and test real low-light images. In my test, darker images cost only 2.0 points and brighter ones 3.4, while noise cost 20.2 and JPEG compression 10.5. The noise that comes with low light is therefore the more urgent problem.

**4. How would you reduce latency for real-time use?** The face detector takes most of the time, so I would replace it first, or track faces between detections. Skipping frames and scoring several faces in one batch also help, and the model could be exported to ONNX and quantised. At present one face takes 12.9 ms on the GPU and 15.1 ms on 8 CPU threads.

**5. What are the practical limitations of facial emotion recognition systems?** They read an expression and not a feeling. They are sensitive to angle, light, covered faces and differences between people and cultures. The training data is noisy and has no demographic labels, and accuracy is moderate. Using them for decisions about people raises serious questions of privacy, consent and fairness. Section 14 covers this in detail.

*Prepared by Mitesh Chavan · December 2026 · https://github.com/miteshchvm/deepfer-emotion-recognition · Presentation video: link to be added*
