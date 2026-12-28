# Handwritten Character Recognition using Convolutional Neural Networks (CNN)

[![Live Demo — Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://handwritten-character-recognition-fcz3hh2iouqhvhuayse86r.streamlit.app/)

**Live Web App:** https://handwritten-character-recognition-fcz3hh2iouqhvhuayse86r.streamlit.app/

A complete, beginner-friendly Deep Learning project for recognizing handwritten **digits (`0–9`) and letters (`A–Z` and 11 distinct lowercase letters)** from images using a **TensorFlow / Keras CNN** trained on the official **NIST EMNIST Balanced** dataset.

Developed as **Internship Task 3 (Handwritten Character Recognition)** and designed for GitHub submission, technical evaluation, local execution, and **Google Colab** GPU training.

---

## Project Overview

Optical Character Recognition (OCR) begins with reliably classifying individual handwritten characters. Unlike the classic MNIST dataset (which only covers digits `0–9`), this project uses **EMNIST Balanced** to classify **47 distinct handwritten characters** across digits, uppercase letters, and distinct lowercase letters.

### Objectives
- Load and inspect the **official NIST EMNIST Balanced** dataset (131,600 real handwritten images).
- Fix EMNIST's transposed image orientation and build a leak-free train / validation / test pipeline.
- Perform Exploratory Data Analysis (EDA) with sample grids, class distribution plots, and preprocessing comparisons.
- Design, explain, and train a compact **3-block Convolutional Neural Network (CNN)** with regularization and callbacks.
- Evaluate objectively on **18,800 completely unseen test images** using accuracy, loss, precision, recall, F1-score, and a normalized 47×47 confusion matrix.
- Save the trained `.keras` model, class-label mapping, and preprocessing config for instant inference without retraining.
- Provide **three ways to run predictions**: Python module/CLI (`src/prediction.py`), interactive **Streamlit web app** (`app.py`), and a standalone **Google Colab / Jupyter notebook** (`notebooks/handwritten_character_recognition.ipynb`).
- Document a clear architectural path to extend isolated character recognition into **word and sentence recognition using CRNN (CNN + BiLSTM + CTC)**.

---

## Dataset Information & Split Selection

- **Dataset:** EMNIST Balanced (*Extended MNIST*, Cohen et al., 2017)
- **Official Source:** [NIST EMNIST (`gzip.zip`)](https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip)
- **Mirror URL:** `https://www.itl.nist.gov/iaui/vip/cs_links/EMNIST/gzip.zip`
- **Total Images:** **131,600** (`112,800` official training + `18,800` official testing)
- **Train / Validation / Test Split used here:**
  - **Training:** `101,520` images (90% of official training set, stratified)
  - **Validation:** `11,280` images (10% of official training set, stratified)
  - **Testing:** `18,800` images (100% untouched official test set — zero data leakage)
- **Image Format:** `28 × 28` grayscale (`uint8`, `0–255`), **white strokes on a black background**
- **Classes (47):**
  - Digits (10): `0 1 2 3 4 5 6 7 8 9`
  - Uppercase (26): `A B C D E F G H I J K L M N O P Q R S T U V W X Y Z`
  - Distinct lowercase (11): `a b d e f g h n q r t`
- **Balance:** Perfectly balanced — **2,400 training images** and **400 testing images** per class.

### Why EMNIST Balanced instead of other splits?

| EMNIST Split | Classes | Train Images | Test Images | Reason for Selecting / Skipping |
| --- | ---: | ---: | ---: | --- |
| Digits / MNIST | 10 | 240,000 / 60,000 | 40,000 / 10,000 | Digits only — no letters |
| Letters | 26 | 124,800 | 20,800 | Letters only — no digits |
| ByClass | 62 | 697,932 | 116,323 | Heavily imbalanced; includes visually indistinguishable pairs (`c/C`, `o/O`, `s/S`) |
| ByMerge | 47 | 697,932 | 116,323 | Merges ambiguous pairs, but remains imbalanced |
| **Balanced (Selected)** | **47** | **112,800** | **18,800** | **Digits + letters, balanced classes, merges 15 ambiguous upper/lower pairs** |

### Important Orientation Fix
Raw EMNIST IDX binary images are stored **transposed** relative to upright reading order. Applying `image.T` (`np.transpose(images, (0, 2, 1))`) restores upright orientation for every image. See `outputs/preprocessing_comparison.png` for a side-by-side visual confirmation.

---

## Technologies Used

- **Python** `3.13`
- **TensorFlow** `2.22.1` / **Keras** `3.16.0`
- **NumPy** & **Pandas** — array manipulation, IDX binary parsing, metrics tables
- **SciPy** — center-of-mass glyph alignment for custom images
- **Pillow (PIL)** — image loading, EXIF orientation, alpha compositing, resizing
- **Matplotlib** & **Seaborn** — EDA, training curves, confusion matrix heatmap, prediction grids
- **Scikit-learn** — stratified train/validation split, classification report, confusion matrix
- **Streamlit** — interactive browser-based image upload & testing UI
- **Jupyter Notebook / Google Colab** — end-to-end executable workflow

---

## Data Preprocessing Steps

1. **Orientation Correction:** Transpose raw EMNIST `(N, 28, 28)` arrays so characters are upright.
2. **Normalization:** Convert pixel intensities from `[0, 255]` (`uint8`) to `[0.0, 1.0]` (`float32`).
3. **Reshaping:** Expand to `(N, 28, 28, 1)` for `Conv2D` input.
4. **Stratified Train / Validation Split:** Split the official training set 90/10 (`random_state=42`, stratified) while keeping the official 18,800-image test set completely unseen.
5. **One-Hot Label Encoding:** Encode class IDs `0–46` into 47-element binary vectors for `categorical_crossentropy`.

For **custom uploaded images**, `preprocess_custom_image()` in [`src/preprocessing.py`](src/preprocessing.py) matches EMNIST formatting:
1. Respects EXIF rotation, composites transparent backgrounds onto white, converts to grayscale.
2. Auto-detects light backgrounds using border median intensity and inverts dark-ink-on-white-paper to white-on-black.
3. Suppresses faint background noise and stretches stroke intensity to `[0, 255]`.
4. Tightly crops to the foreground bounding box, resizes proportionally to fit inside `20×20`, and centers inside a `28×28` black canvas using **center of mass** (matching NIST/EMNIST construction).
5. Normalizes to `[0.0, 1.0]` `float32` and reshapes to `(1, 28, 28, 1)`.

---

## CNN Architecture

A compact, well-regularized **3-block Convolutional Neural Network** (`399,919` trainable parameters, **4.85 MB** saved `.keras` file):

| Stage | Layer(s) | Output Shape | Purpose |
| --- | --- | --- | --- |
| Input | `Input(shape=(28, 28, 1))` | `(28, 28, 1)` | Single-channel normalized character image |
| Block 1 | `Conv2D(32, 3×3, same, ReLU)` → `MaxPool2D(2×2)` | `(14, 14, 32)` | Extracts basic strokes and edges |
| Block 2 | `Conv2D(64, 3×3, same, ReLU)` → `MaxPool2D(2×2)` → `Dropout(0.25)` | `(7, 7, 64)` | Learns curves, corners, and arcs |
| Block 3 | `Conv2D(128, 3×3, same, ReLU)` → `MaxPool2D(2×2)` → `Dropout(0.25)` | `(3, 3, 128)` | Captures loops, junctions, and character parts |
| Head | `Flatten` → `Dense(256, ReLU)` → `Dropout(0.45)` | `(256,)` | Combines spatial features for classification |
| Output | `Dense(47, softmax)` | `(47,)` | Probability distribution across all 47 classes |

- **Optimizer:** `Adam` (`learning_rate=0.0015`)
- **Loss Function:** `categorical_crossentropy`
- **Callbacks:** `ModelCheckpoint` (saves best `val_accuracy`), `EarlyStopping` (`patience=5`, `restore_best_weights=True`), `ReduceLROnPlateau` (`factor=0.5`, `patience=2`, `min_lr=1e-5`)

---

## Training Procedure & Actual Evaluation Results

All metrics below come directly from actual execution on **18,800 completely unseen EMNIST Balanced test images** (TensorFlow `2.22.1`, CPU, 14 epochs, batch size `256`, total training time `24.17 min` locally; ~1–2 min on Google Colab T4 GPU).

| Metric | Actual Measured Value |
| --- | ---: |
| **Test Accuracy** | **89.08%** |
| **Test Loss** | **0.3105** |
| **Best Validation Accuracy** | **89.41%** (Epoch 14) |
| **Best Validation Loss** | **0.3011** (Epoch 14) |
| **Macro Precision** | **89.20%** |
| **Macro Recall** | **89.08%** |
| **Macro F1-Score** | **89.00%** |
| **Weighted F1-Score** | **89.00%** |
| **Trainable Parameters** | **399,919** |
| **Saved Model Size** | **4.85 MB** |

- Training stopped cleanly with **no overfitting** (validation loss decreased steadily from `0.4393` in Epoch 1 to `0.3011` in Epoch 14). Full epoch logs: [`outputs/training_history.csv`](outputs/training_history.csv).
- **Highest-performing classes (F1):** `W` (`99.13%`), `3` (`99.00%`), `E` (`99.00%`), `A` (`98.88%`), `B` (`98.12%`), `K` (`97.98%`), `M` (`97.88%`), `X` (`97.86%`), `7` (`97.64%`), `e` (`97.39%`).
- **Top visually ambiguous confused pairs (expected in isolated EMNIST Balanced):**
  1. `F` ↔ `f` (`148` + `107` errors)
  2. `L` → `1` (`133`), `I` → `1` (`91`), `1` → `L` (`63`), `L` → `I` (`59`), `1` → `I` (`54`)
  3. `O` ↔ `0` (`122` + `92` errors)
  4. `q` → `9` (`111` errors)
- Full per-class Precision / Recall / F1 table: [`outputs/classification_report.txt`](outputs/classification_report.txt) and [`outputs/classification_report.csv`](outputs/classification_report.csv).

### Custom Image Prediction Verification (`src/prediction.py`)
Reloaded the saved `models/handwritten_cnn_model.keras` without retraining and tested all **10 real unseen sample PNGs** (mixing `28×28` white-on-black and `140×140` dark-on-white paper scans):

| Sample File | Style | True | Predicted | Confidence | Result |
| --- | --- | :---: | :---: | ---: | :---: |
| `sample_digit_0_emnist28.png` | white on black `28×28` | `0` | `0` | 66.50% | PASS |
| `sample_digit_3_paper.png` | dark on white `140×140` | `3` | `3` | 99.52% | PASS |
| `sample_digit_7_paper.png` | dark on white `140×140` | `7` | `7` | 29.85% | PASS |
| `sample_upper_A_paper.png` | dark on white `140×140` | `A` | `A` | 99.39% | PASS |
| `sample_upper_B_paper.png` | dark on white `140×140` | `B` | `B` | 60.65% | PASS |
| `sample_upper_G_emnist28.png` | white on black `28×28` | `G` | `G` | 99.27% | PASS |
| `sample_upper_R_paper.png` | dark on white `140×140` | `R` | `R` | 99.99% | PASS |
| `sample_lower_a_paper.png` | dark on white `140×140` | `a` | `a` | 98.06% | PASS |
| `sample_lower_e_paper.png` | dark on white `140×140` | `e` | `e` | 99.99% | PASS |
| `sample_lower_t_paper.png` | dark on white `140×140` | `t` | `t` | 72.11% | PASS |

**10 / 10 exact matches.**

---

## Visualizations

| Visualization | File |
| --- | --- |
| Sample handwritten characters (upright orientation) | `outputs/sample_images.png` |
| Class distribution across all 47 classes | `outputs/class_distribution.png` |
| Raw vs oriented vs normalized comparison | `outputs/preprocessing_comparison.png` |
| Training vs validation accuracy curve | `outputs/accuracy_graph.png` |
| Training vs validation loss curve | `outputs/loss_graph.png` |
| Normalized 47×47 confusion matrix heatmap | `outputs/confusion_matrix.png` |
| Correctly classified test samples | `outputs/prediction_examples.png` |
| Misclassified test samples | `outputs/misclassified_examples.png` |
| Custom image prediction breakdown | `outputs/sample_prediction.png` |

---

## Project Structure

```text
Handwritten_Character_Recognition/
├── dataset/
│   ├── emnist-balanced-train-images-idx3-ubyte.gz
│   ├── emnist-balanced-train-labels-idx1-ubyte.gz
│   ├── emnist-balanced-test-images-idx3-ubyte.gz
│   ├── emnist-balanced-test-labels-idx1-ubyte.gz
│   └── emnist-balanced-mapping.txt
├── notebooks/
│   └── handwritten_character_recognition.ipynb
├── models/
│   ├── handwritten_cnn_model.keras
│   ├── class_mapping.json
│   └── preprocessing_config.json
├── outputs/
│   ├── sample_images.png
│   ├── class_distribution.png
│   ├── class_distribution.csv
│   ├── preprocessing_comparison.png
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── confusion_matrix.png
│   ├── prediction_examples.png
│   ├── misclassified_examples.png
│   ├── sample_prediction.png
│   ├── classification_report.txt
│   ├── classification_report.csv
│   ├── training_history.csv
│   └── evaluation_metrics.json
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   └── prediction.py
├── test_samples/
│   ├── manifest.json
│   └── sample_*.png
├── app.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run on Google Colab (Recommended for Fast GPU Training)
1. Upload [`notebooks/handwritten_character_recognition.ipynb`](notebooks/handwritten_character_recognition.ipynb) to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all**. The notebook automatically downloads the official EMNIST Balanced files from NIST, trains the CNN, evaluates it, saves `.keras` + configs, and launches an interactive image upload widget.

### 3. Train Locally via Python
```bash
python -m src.train --epochs 14 --batch-size 256 --learning-rate 0.0015
```

### 4. Predict a Single Image from the Command Line
```bash
python -m src.prediction test_samples/sample_upper_A_paper.png --save outputs/sample_prediction.png
```

### 5. Launch the Interactive Streamlit Testing Interface
```bash
streamlit run app.py
```

---

## Future Improvements & Extension to Full Words / Sentences (CRNN)

- **Word & Sentence Recognition (CRNN):** Reuse the CNN convolutional blocks as a spatial feature extractor, feed width-wise feature sequences into **Bidirectional LSTM / GRU** layers, and train end-to-end with **CTC Loss** on datasets like **IAM Handwriting Database** or **CVL**.
- **Data Augmentation:** Add mild random affine shifts, slight rotations (±8°), and elastic stroke thickness variation to boost robustness on real phone photos.
- **Line & Character Segmentation:** Add OpenCV contour/projection-profile segmentation to split photographed words into individual characters before CNN classification.
- **Deployment:** Export to TensorFlow Lite / ONNX for lightweight mobile or browser-based real-time inference.
