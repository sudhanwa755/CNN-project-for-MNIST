<div align="center">

<img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
<img src="https://img.shields.io/badge/Keras-API-D00000?style=for-the-badge&logo=keras&logoColor=white"/>
<img src="https://img.shields.io/badge/Accuracy-99%25-brightgreen?style=for-the-badge"/>
<img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>

# 🧠 Handwritten Digit Recognition with CNN

**Deep Learning · Computer Vision · MNIST · TensorFlow/Keras**

A production-quality Convolutional Neural Network that classifies handwritten digits with **98–99% accuracy** — built to demonstrate the complete deep learning workflow from raw pixels to prediction.

[View Demo](#-prediction-visualization) · [Quick Start](#-quick-start) · [Architecture](#-cnn-architecture) · [Results](#-results)

</div>

---

## 📌 What Is This?

This project trains a CNN on the MNIST dataset — 70,000 handwritten digit images — to recognize digits from **0 to 9**. It's not just a classifier: it's a full end-to-end deep learning pipeline covering preprocessing, training, evaluation, and visualization.

```
Input Image (28×28px)  →  CNN  →  Digit Prediction (0–9)
```

---

## ✨ Highlights

| Feature | Detail |
|---|---|
| 🎯 **Test Accuracy** | 98–99% |
| 🏗 **Model** | Custom CNN with BatchNorm + Dropout |
| 📊 **Evaluation** | Accuracy/Loss curves + Confusion Matrix |
| 🖼 **Visualization** | Side-by-side predicted vs. actual digit display |
| ⚡ **Framework** | TensorFlow 2.x / Keras |
| 📦 **Dataset** | MNIST (auto-downloaded, no setup needed) |

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/your-username/MNIST-CNN.git
cd MNIST-CNN
```

### 2. Install dependencies
```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn
```

### 3. Run
```bash
python cnn_mnist.py
```

That's it. The MNIST dataset downloads automatically on first run.

---

## 🗂 Project Structure

```
MNIST-CNN/
├── cnn_mnist.py        # Main training script
├── requirements.txt    # Python dependencies
└── README.md
```

---

## 🖼 Dataset — MNIST

| Split | Images | Size | Format |
|---|---|---|---|
| Training | 60,000 | 28 × 28 px | Grayscale |
| Testing | 10,000 | 28 × 28 px | Grayscale |
| Classes | 10 | Digits 0–9 | — |

```python
from tensorflow.keras.datasets import mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
```

---

## 🧹 Data Preprocessing

Three steps prepare raw images for training:

**Normalization** — pixel values scaled from `[0, 255]` → `[0.0, 1.0]`
```python
x_train = x_train / 255.0
```

**Reshaping** — add channel dimension for CNN compatibility
```python
x_train = x_train.reshape(-1, 28, 28, 1)   # (N, H, W, C)
```

**One-Hot Encoding** — integer labels converted to class vectors
```python
# 5  →  [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
y_train = to_categorical(y_train, 10)
```

---

## 🏗 CNN Architecture

```
┌─────────────────────────────────────────────────────┐
│  Input          28 × 28 × 1                         │
├─────────────────────────────────────────────────────┤
│  Conv2D         32 filters, 3×3, ReLU               │
│  BatchNorm                                          │
│  MaxPooling     2×2                                 │
├─────────────────────────────────────────────────────┤
│  Conv2D         64 filters, 3×3, ReLU               │
│  BatchNorm                                          │
│  MaxPooling     2×2                                 │
├─────────────────────────────────────────────────────┤
│  Flatten                                            │
│  Dense          128 neurons, ReLU                   │
│  Dropout        0.5                                 │
├─────────────────────────────────────────────────────┤
│  Output         10 neurons, Softmax                 │
└─────────────────────────────────────────────────────┘
```

### Key Design Choices

**BatchNormalization** — stabilizes and speeds up training by normalizing layer activations between each convolution block.

**Dropout (0.5)** — randomly disables half the neurons during training, preventing the model from memorizing training data (overfitting).

**Softmax output** — converts raw scores into probabilities across all 10 digit classes. The predicted digit is the one with the highest probability.

```python
# Example output for an image of the digit "7"
[0.00, 0.00, 0.01, 0.00, 0.00, 0.00, 0.00, 0.98, 0.01, 0.00]
#  0     1     2     3     4     5     6     7 ✓   8     9
```

---

## ⚙️ Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Epochs | 10 |
| Batch Size | 64 |
| Validation Split | 20% |

---

## 📈 Results

### Accuracy & Loss Curves

Training and validation metrics are plotted after training to diagnose:
- **Overfitting** — validation loss rises while training loss drops
- **Underfitting** — both losses remain high
- **Good fit** — training and validation curves track closely

### Confusion Matrix

A heatmap reveals which digit pairs the model most frequently confuses (e.g., `3 ↔ 5`, `4 ↔ 9`) — guiding further improvements.

### Prediction Visualization

Sample predictions displayed as image grids with labels:
```
┌───────┐  ┌───────┐  ┌───────┐
│  [7]  │  │  [2]  │  │  [9]  │
│ P:7 ✓ │  │ P:2 ✓ │  │ P:4 ✗ │
└───────┘  └───────┘  └───────┘
   P = Predicted    A = Actual
```

---

## 🔑 Concepts Covered

<details>
<summary><b>Convolutional Layer</b></summary>

Learnable filters scan across the image producing **feature maps** — internal representations that capture edges, curves, and shapes. Early layers detect simple patterns; deeper layers combine them into complex features.

</details>

<details>
<summary><b>ReLU Activation</b></summary>

`f(x) = max(0, x)` — kills negative activations, introduces non-linearity, and avoids the vanishing gradient problem that cripples deep networks using sigmoid or tanh.

</details>

<details>
<summary><b>Max Pooling</b></summary>

Downsamples feature maps by taking the maximum value in each 2×2 window. Reduces spatial dimensions, cutting computation and adding a degree of translation invariance.

</details>

<details>
<summary><b>Batch Normalization</b></summary>

Normalizes each mini-batch of activations during training. Reduces sensitivity to weight initialization, allows higher learning rates, and acts as a mild regularizer.

</details>

<details>
<summary><b>Categorical Crossentropy Loss</b></summary>

`L = -Σ y_true · log(y_pred)` — penalizes confident wrong predictions heavily, driving the model to assign high probability to the correct class.

</details>

---

## 🌍 Real-World Applications

The techniques in this project power:

- 🏦 Bank cheque and postal code reading
- 🚗 License plate recognition
- 🏥 Medical image analysis (radiology, pathology)
- 📄 Document digitization & OCR
- ✍️ Signature verification systems

---

## 🔭 Roadmap

- [ ] Data augmentation (rotation, zoom, shift)
- [ ] Transfer learning with pretrained backbones
- [ ] Real-time recognition via webcam
- [ ] Streamlit web app deployment
- [ ] Model export (TFLite, ONNX)
- [ ] Hyperparameter search with Keras Tuner

---

## 🛠 Tech Stack

`Python` · `TensorFlow 2.x` · `Keras` · `NumPy` · `Matplotlib` · `Seaborn` · `Scikit-learn`

---

## 👨‍💻 Author

**Sudhanwa Kulkarni** — passionate about AI, Deep Learning, and Computer Vision.

---

## 📜 License

This project is released under the [MIT License](LICENSE).

---

<div align="center">

If this project helped you, consider giving it a ⭐ — it helps others find it too.

</div>
