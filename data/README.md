# Data: FER2013

The face images are **not included in this repository**, because the copy used here has no clear licence for republishing. This page explains where to get them and where to put them. The demo and the saved models work without them.

## Source

| Item | Value |
|---|---|
| File used | [Google Drive archive](https://drive.google.com/file/d/1WxFwPgUTPHAIgXHVuPntH9pXQGiKda6F/view?usp=sharing) linked in the AlmaBetter Module 11 project brief (Project ID 99) |
| File ID | `1WxFwPgUTPHAIgXHVuPntH9pXQGiKda6F` |
| Downloaded | 21 December 2026 |
| Archive size | 126,358,582 bytes |
| SHA-256 | `ec6638693aa901b8b95ce714eedd4badd55bb60f1199e3ef0ca12b69ad8da8f9` |
| Origin | FER2013, from *Challenges in Representation Learning* (Goodfellow et al., 2013), an ICML workshop. The contest is on [Kaggle](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge) |
| Licence | None is given with the course file. Check the terms at the source before you use or share the images |

The original FER2013 release has 28,709 training images and two test parts of 3,589 images. The course copy has the same total of 35,887 images but a different split (28,821 and 7,066). To repeat my results, use the course file.

## Download and folder layout

```bash
pip install gdown
gdown 1WxFwPgUTPHAIgXHVuPntH9pXQGiKda6F -O fer2013.zip
```

The archive holds the same images twice. Copy `images/train` and `images/validation` into `data/fer2013/` and ignore the nested `images/images` folder:

```text
data/fer2013/
├── train/         28,821 images
│   └── angry/  disgust/  fear/  happy/  neutral/  sad/  surprise/
└── validation/     7,066 images, used as the test set
    └── angry/  disgust/  fear/  happy/  neutral/  sad/  surprise/
```

All images are 48×48 grayscale JPEG files, 53.9 MB in total. I found no corrupt or empty files.

| Emotion | Train | Test | Total |
|---|---:|---:|---:|
| angry | 3,993 | 960 | 4,953 |
| disgust | 436 | 111 | 547 |
| fear | 4,103 | 1,018 | 5,121 |
| happy | 7,164 | 1,825 | 8,989 |
| neutral | 4,982 | 1,216 | 6,198 |
| sad | 4,938 | 1,139 | 6,077 |
| surprise | 3,205 | 797 | 4,002 |
| Total | 28,821 | 7,066 | 35,887 |

## Known problems in the data

- There are 1,853 redundant exact copies in 1,516 groups of identical images.
- 542 test images (7.67%) have an exact copy in the training folder. After duplicates are removed and the training images are split 90/10, 491 of these copies are in the training part and 51 in validation.
- 57 groups of identical images carry two different labels.
- Mean brightness ranges from 0 to 248 (median 130). 1.98% of the images are very dark (below 60) and 1.37% very bright (above 200).

The notebook removes exact copies from the training folder (28,821 to 27,560 images) and splits the rest into 24,804 for training and 2,756 for validation. The test set stays complete. A second score uses only the 6,575 test images without a copy in the training part. The details are in `reports/results/data_audit.json` and in Section 2 of the report.

## Demo images

| File | Origin |
|---|---|
| `demo/astronaut.png` | Public-domain NASA portrait of Eileen Collins, from the scikit-image sample data |
| `demo/astronaut_predicted.png` | The same portrait with the predicted label |

With the dataset in place, the notebook also writes `demo/group_scene_synthetic.png` (three test faces on a plain background), its predicted version and four test faces in `demo/sample_crops/`. They contain dataset images, so they are not published.
