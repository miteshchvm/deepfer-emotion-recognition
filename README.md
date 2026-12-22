# DeepFER: Facial Emotion Recognition Using Deep Learning

DeepFER recognises seven facial expressions (angry, disgust, fear, happy, neutral, sad and surprise) in photos. I trained a small convolutional network from scratch on the FER2013 dataset and compared it with a classical HOG model and with a pretrained MobileNetV3-Small. The project includes a command-line tool and a local web page that find the faces in a photo and label them. It is my project for Module 11, Deep Learning for Computer Vision.

## Results

| Model | Test accuracy | Test macro-F1 | Accuracy without copied images |
|---|---:|---:|---:|
| Always "happy" | 25.8% | 0.059 | 26.8% |
| HOG + linear SVM | 46.5% | 0.366 | 45.5% |
| MobileNetV3-Small, fine-tuned for 6 epochs | 53.4% | 0.448 | 52.8% |
| **DeepFER-CNN (selected)** | **63.5%** | **0.539** | **62.7%** |

The test set has 7,066 images. While checking the data I found that 542 of them also exist in the training folder. After my training/validation split, 491 still have a copy among the training images. The last column leaves those out, and it is the better estimate for new faces.

*Happy* and *surprise* are recognised well (89% and 78% of the faces are found). *Fear* (31%) and *disgust* (6%) are not. The complete pipeline takes 12.9 ms for a photo with one face on an RTX 5060 (77 FPS) and 15.1 ms on 8 CPU threads.

![Accuracy and macro-F1 of all models](reports/figures/fig_10_model_comparison.png)

Two labels in this chart (62.5 and 53.8) were rounded twice. The exact values are 62.6 and 53.9.

![Confusion matrix of the selected model](reports/figures/fig_11_confusion_matrix.png)

## Data

FER2013 has 35,887 grayscale face images of 48×48 pixels (Goodfellow et al., 2013). I used the copy linked in the course brief, which has 28,821 training and 7,066 test images. The original release is split differently, so these scores cannot be compared directly with published ones.

The copy has no clear licence, so **the images are not in this repository**. [data/README.md](data/README.md) gives the download link, the checksum and the folder layout. The files belong in `data/fer2013/train/<emotion>/` and `data/fer2013/validation/<emotion>/`.

The trained models, the demo and all saved results work without the dataset. Only a new run of the notebook needs it.

## Approach

1. Check every file, find exact duplicates by hash, and remove them from the training images.
2. Split the training images into 24,804 for training and 2,756 for validation.
3. Train a HOG baseline, a four-block CNN with 1.17 million parameters, and MobileNetV3-Small with a frozen and with a partly trained backbone.
4. Select the model by macro-F1 on validation, then score the test set.
5. Look at the errors, the confidence values, the effect of the copied images, robustness to noise and blur, and Grad-CAM heat maps.

## Run the demo

The commands were tested on Windows 11 with Python 3.13.

```bash
git clone https://github.com/miteshchvm/deepfer-emotion-recognition.git
cd deepfer-emotion-recognition
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Start the web page and open <http://127.0.0.1:7861/>. Stop it with Ctrl+C.

```bash
python scripts/serve_demo.py
```

Predict one photo, or a folder of face crops, from the command line:

```bash
python scripts/predict_example.py data/demo/astronaut.png --detect-face
python scripts/predict_example.py path/to/face_crops
```

`python scripts/realtime_webcam.py` is meant for a webcam. I have not run it yet.

To repeat the training, add the dataset and run `python scripts/build_notebook.py`. This took 17.8 minutes on my GPU and overwrites the saved models and results. For a GPU, install PyTorch from the `cu130` index instead of `cpu`.

## Repository structure

```text
data/        data notes and demo images
models/      trained models, metrics and test predictions
notebooks/   the executed notebook
reports/     report, figures and result tables
scripts/     demo, prediction and notebook scripts
slides/      presentation
src/deepfer/ Python package: data, models, training, evaluation, demo
```

## Documents

- [Report (PDF)](reports/DeepFER_Report.pdf), also as [Word](reports/DeepFER_Report.docx) and [Markdown](reports/DeepFER_Report.md)
- [Notebook](notebooks/DeepFER_Facial_Emotion_Recognition.ipynb)
- [Slides (PDF)](slides/DeepFER_Slides.pdf) and [PowerPoint](slides/DeepFER_Slides.pptx)
- Presentation video: link to be added.

## Limitations

- The model reads an expression in a photo. It does not know what a person feels and should not be used for decisions about people.
- It finds only 7 of 111 *disgust* faces, and all 7 have a copy in the training images.
- Noise lowers accuracy by 20.2 points and blur by 12.2 points in my test.
- FER2013 has no labels for age, gender or ethnicity, so I could not check fairness.
- The face detector works for frontal faces only.
- Training was short, and only one seed was used for the reported results.

## Author

Mitesh Chavan, MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter. December 2026.
