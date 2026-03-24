# 😷 Face Mask Detection System

A real-time face mask detection system built with **Deep Learning** using two model architectures: a **Custom CNN** and **MobileNetV2** (Transfer Learning). Supports webcam, image, video inference, and a **Flask web application** for browser-based detection.

---

## ✨ Features

- 🧠 **Dual model support**: Custom 4-block CNN vs. MobileNetV2 (pretrained on ImageNet)
- 📸 **Multiple inference sources**: Webcam, static image, video file
- 🌐 **Web application**: Upload images or stream webcam directly in the browser
- 📊 **Rich evaluation outputs**: Training curves, confusion matrices, ROC curves, prediction samples
- 🔄 **Data augmentation**: Rotation, zoom, flip, brightness shift for robust training
- 🏆 **MobileNetV2 accuracy: 99.5%** on 992 test samples

---

## 📁 Project Structure

```
face_mask_detection/
├── Face_Mask_Dataset/
│   ├── with_mask/          ← Masked face images
│   └── without_mask/       ← Unmasked face images
├── models/                 ← Saved .h5 / .keras model weights
├── results/                ← Training plots, confusion matrices, metrics
├── src/
│   ├── models.py           ← Custom CNN & MobileNetV2 architectures
│   ├── data_preprocessing.py ← Data loading, augmentation pipeline
│   ├── train.ipynb         ← Training notebook
│   ├── detect.py           ← Real-time detection script
│   └── face_detector/      ← OpenCV DNN face detector weights
├── templates/
│   └── index.html          ← Flask web UI
├── static/                 ← Static assets (CSS, JS)
├── app.py                  ← Flask web server
├── setup.py                ← Environment setup script
└── requirements.txt
```

---

## ⚙️ Installation

```bash
# 1. Clone or download the project
cd face_mask_detection

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run setup (downloads face detector weights, verifies environment)
python setup.py
```

### Dependencies

| Package | Version |
|---|---|
| TensorFlow | ≥ 2.10.0 |
| OpenCV | ≥ 4.7.0 |
| NumPy | ≥ 1.23.0 |
| Matplotlib | ≥ 3.6.0 |
| scikit-learn | ≥ 1.2.0 |
| Flask | ≥ 2.3.0 |
| Pillow | ≥ 9.4.0 |
| imutils | ≥ 0.5.4 |
| seaborn | ≥ 0.12.0 |

---

## 📦 Dataset

The following public datasets are recommended:

| Dataset | Link | Size |
|---|---|---|
| Face Mask 12K Images | [Kaggle](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset) | ~12,000 images |

After downloading, arrange images into:
```
Face_Mask_Dataset/
├── with_mask/      ← .jpg images of masked faces
└── without_mask/   ← .jpg images of unmasked faces
```

---

## 🧠 Model Architectures

### 1. Custom CNN

A sequential CNN with **4 convolutional blocks**, each containing:
`Conv2D → BatchNormalization → ReLU → MaxPooling → Dropout`

| Layer | Filters | Notes |
|---|---|---|
| Block 1 | 32 | Input: 128×128×3 |
| Block 2 | 64 | |
| Block 3 | 128 | |
| Block 4 | 256 | |
| Dense | 512 | + L2 regularization + Dropout (0.5) |
| Output | 1 | Sigmoid (binary classification) |

### 2. MobileNetV2 (Transfer Learning)

- **Base model**: MobileNetV2 pretrained on ImageNet (frozen initially)
- **Head**: `GlobalAveragePooling2D → Dense(256, ReLU) → BatchNorm → Dropout(0.5) → Sigmoid`
- **Fine-tuning**: Base layers unfrozen from layer 100 onwards for second training phase
- **Input size**: 224×224×3

---

## 🏋️ Training

Open and run the training notebook:

```bash
jupyter notebook src/train.ipynb
```

The notebook covers the full pipeline: data loading → augmentation → model building → training → evaluation.

**Training outputs saved to:**

| File | Description |
|---|---|
| `models/custom_cnn_final.keras` | Saved Custom CNN model |
| `models/mobilenetv2_final.keras` | Saved MobileNetV2 model |
| `results/*_history.png` | Training & validation curves |
| `results/*_confusion_matrix.png` | Confusion matrix |
| `results/roc_curves.png` | ROC curves for both models |
| `results/model_comparison.png` | Side-by-side metric comparison |
| `results/metrics_summary.json` | Accuracy, F1-score summary |

---

## 📊 Results

| Model | Accuracy | F1-Score | Test Samples |
|---|---|---|---|
| **MobileNetV2** | **99.50%** | **99.48%** | 992 |
| Custom CNN | - | - | - |

> MobileNetV2 achieves near-perfect performance thanks to ImageNet pretrained features and two-phase fine-tuning.

---

## 🎯 Real-time Detection

Run inference using `src/detect.py`:

```bash
# Webcam (real-time)
python src/detect.py --source webcam --model models/mobilenetv2_final.keras

# Static image
python src/detect.py --source photo.jpg --model models/custom_cnn_final.keras

# Video file
python src/detect.py --source video.mp4 --model models/mobilenetv2_final.keras

# Save output to file
python src/detect.py --source photo.jpg --model models/mobilenetv2_final.keras --save output.jpg
```

**Hotkey:** Press `Q` to quit the detection window.

Detection uses OpenCV's DNN-based face detector to locate faces before classifying each crop with the trained model.

**Bounding box colors:**
- 🟢 **Green** — Mask detected
- 🔴 **Red** — No mask detected

---

## 🌐 Web Application

A Flask-based web interface for browser-based detection:

```bash
python app.py
# Open: http://localhost:5000
```

**Features:**
- 📁 **Image upload** — Upload any image and get instant detection results
- 🎥 **Live webcam** — Real-time detection streamed through the browser
- 📊 **Statistics** — Count of Mask / No Mask faces in the frame
- 🎨 **Bounding boxes** — Color-coded overlays on detected faces

---

## 🗂️ Results Gallery

| Output | File |
|---|---|
| CNN Architecture | `results/cnn_architecture.png` |
| Training History (CNN) | `results/Custom CNN_history.png` |
| Training History (MobileNetV2) | `results/MobileNetV2_history.png` |
| Confusion Matrix (CNN) | `results/cnn_confusion_matrix.png` |
| Confusion Matrix (MobileNetV2) | `results/MobileNetV2_confusion_matrix.png` |
| ROC Curves | `results/roc_curves.png` |
| Model Comparison | `results/model_comparison.png` |
| Sample Predictions | `results/cnn_predictions.png`, `results/mn2_predictions.png` |
| Data Augmentation | `results/data_augmentation.png` |
| Data Distribution | `results/data_distribution.png` |

---

## 🛠️ Tech Stack

- **Deep Learning**: TensorFlow / Keras
- **Computer Vision**: OpenCV (DNN face detector)
- **Web Framework**: Flask
- **Data Science**: NumPy, Matplotlib, scikit-learn, seaborn
- **Training Notebook**: Jupyter

---

## 📄 License

This project is intended for educational and research purposes.
