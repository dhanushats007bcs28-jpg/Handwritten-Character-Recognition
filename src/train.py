"""
End-to-end training, evaluation, and visualization pipeline for Handwritten Character
Recognition using a Convolutional Neural Network (CNN) on EMNIST Balanced.

Run from project root:
    python -m src.train

Generated artifacts:
    models/handwritten_cnn_model.keras
    models/class_mapping.json
    models/preprocessing_config.json
    outputs/sample_images.png
    outputs/class_distribution.png
    outputs/preprocessing_comparison.png
    outputs/accuracy_graph.png
    outputs/loss_graph.png
    outputs/confusion_matrix.png
    outputs/prediction_examples.png
    outputs/misclassified_examples.png
    outputs/sample_prediction.png
    outputs/classification_report.txt
    outputs/classification_report.csv
    outputs/training_history.csv
    outputs/evaluation_metrics.json
    test_samples/*.png
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict

# Set a writable Matplotlib cache directory to avoid warnings in restricted envs
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".mplcache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from .model import build_cnn_model, get_training_callbacks
from .prediction import predict_character, visualize_prediction
from .preprocessing import (
    DEFAULT_DATASET_DIR,
    PROJECT_ROOT,
    fix_emnist_orientation,
    load_emnist_balanced,
    preprocess_dataset,
    save_class_mapping,
    save_preprocessing_config,
)

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TEST_SAMPLES_DIR = PROJECT_ROOT / "test_samples"

MODEL_PATH = MODELS_DIR / "handwritten_cnn_model.keras"
MAPPING_PATH = MODELS_DIR / "class_mapping.json"
CONFIG_PATH = MODELS_DIR / "preprocessing_config.json"


def set_global_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def save_sample_images_grid(
    X_raw: np.ndarray,
    y_int: np.ndarray,
    class_mapping: Dict[int, str],
    save_path: Path,
    rows: int = 5,
    cols: int = 10,
) -> None:
    """Plot a grid of upright EMNIST sample images covering all 47 classes."""
    X_fixed = fix_emnist_orientation(X_raw)
    total_slots = rows * cols
    num_classes = len(class_mapping)

    # Pick one example from each class first, then fill remaining slots randomly
    chosen_indices = []
    for cls_id in range(num_classes):
        idx = int(np.where(y_int == cls_id)[0][0])
        chosen_indices.append(idx)
    remaining = total_slots - len(chosen_indices)
    if remaining > 0:
        rng = np.random.default_rng(42)
        extra = rng.choice(len(y_int), size=remaining, replace=False)
        chosen_indices.extend(extra.tolist())

    fig, axes = plt.subplots(rows, cols, figsize=(14, 7.5), dpi=140)
    fig.suptitle(
        "EMNIST Balanced — Sample Handwritten Characters (Corrected Upright Orientation)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    for ax, idx in zip(axes.flat, chosen_indices):
        cls_id = int(y_int[idx])
        ax.imshow(X_fixed[idx], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"'{class_mapping[cls_id]}' ({cls_id})", fontsize=9)
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_class_distribution_plot(
    y_train_all: np.ndarray,
    y_test_int: np.ndarray,
    class_mapping: Dict[int, str],
    save_path: Path,
) -> pd.DataFrame:
    """Plot the number of training and test samples per character class."""
    train_counts = np.bincount(y_train_all, minlength=len(class_mapping))
    test_counts = np.bincount(y_test_int, minlength=len(class_mapping))

    df = pd.DataFrame(
        {
            "class_id": list(range(len(class_mapping))),
            "character": [class_mapping[i] for i in range(len(class_mapping))],
            "train_samples": train_counts,
            "test_samples": test_counts,
            "total_samples": train_counts + test_counts,
        }
    )

    fig, ax = plt.subplots(figsize=(16, 5.5), dpi=140)
    x = np.arange(len(df))
    width = 0.42
    ax.bar(x - width / 2, df["train_samples"], width=width, color="#2563eb", label="Train (2,400 / class)")
    ax.bar(x + width / 2, df["test_samples"], width=width, color="#0d9488", label="Test (400 / class)")

    ax.set_xticks(x)
    ax.set_xticklabels(df["character"], fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.set_xlabel("Character Class (0–9, A–Z, and 11 Distinct Lowercase Letters)", fontsize=11)
    ax.set_title(
        "EMNIST Balanced — Class Distribution (47 Classes, 131,600 Total Images)",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df


def save_preprocessing_comparison(
    X_raw: np.ndarray,
    y_int: np.ndarray,
    class_mapping: Dict[int, str],
    save_path: Path,
) -> None:
    """Visualize raw NIST layout vs upright fix vs normalized CNN input tensor."""
    sample_chars = ["0", "3", "7", "A", "B", "G", "R", "a"]
    inv_map = {v: k for k, v in class_mapping.items()}
    chosen = [int(np.where(y_int == inv_map[ch])[0][0]) for ch in sample_chars]

    fig, axes = plt.subplots(3, len(chosen), figsize=(13, 5.4), dpi=140)
    row_titles = [
        "1. Raw IDX\n(Transposed)",
        "2. Oriented\n(image.T)",
        "3. Normalized\n([0.0, 1.0] Float)",
    ]

    for col_idx, sample_idx in enumerate(chosen):
        raw_img = X_raw[sample_idx]
        fixed_img = fix_emnist_orientation(raw_img)
        norm_img = fixed_img.astype(np.float32) / 255.0
        ch = class_mapping[int(y_int[sample_idx])]

        axes[0, col_idx].imshow(raw_img, cmap="gray", vmin=0, vmax=255)
        axes[0, col_idx].set_title(f"Class '{ch}'", fontsize=10, fontweight="bold")
        axes[1, col_idx].imshow(fixed_img, cmap="gray", vmin=0, vmax=255)
        im2 = axes[2, col_idx].imshow(norm_img, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[2, col_idx].set_xlabel(f"max={norm_img.max():.2f}", fontsize=8)

        for row_idx in range(3):
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])

    for row_idx, title in enumerate(row_titles):
        axes[row_idx, 0].set_ylabel(title, fontsize=10, fontweight="bold")

    fig.suptitle(
        "Visual Comparison: Raw EMNIST Layout vs Preprocessed CNN Input",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(
    history_df: pd.DataFrame,
    accuracy_path: Path,
    loss_path: Path,
) -> None:
    """Save separate training vs validation accuracy and loss curves."""
    epochs = history_df["epoch"]
    best_acc_idx = int(history_df["val_accuracy"].idxmax())
    best_loss_idx = int(history_df["val_loss"].idxmin())

    # Accuracy graph
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=140)
    ax.plot(epochs, history_df["accuracy"] * 100, marker="o", linewidth=2, label="Training Accuracy", color="#2563eb")
    ax.plot(epochs, history_df["val_accuracy"] * 100, marker="s", linewidth=2, label="Validation Accuracy", color="#0d9488")
    ax.axvline(epochs.iloc[best_acc_idx], color="#64748b", linestyle="--", alpha=0.7,
               label=f"Best Val Acc: {history_df['val_accuracy'].iloc[best_acc_idx]*100:.2f}% (Epoch {int(epochs.iloc[best_acc_idx])})")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("CNN Training vs Validation Accuracy (EMNIST Balanced)", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(accuracy_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Loss graph
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=140)
    ax.plot(epochs, history_df["loss"], marker="o", linewidth=2, label="Training Loss", color="#dc2626")
    ax.plot(epochs, history_df["val_loss"], marker="s", linewidth=2, label="Validation Loss", color="#f59e0b")
    ax.axvline(epochs.iloc[best_loss_idx], color="#64748b", linestyle="--", alpha=0.7,
               label=f"Lowest Val Loss: {history_df['val_loss'].iloc[best_loss_idx]:.4f} (Epoch {int(epochs.iloc[best_loss_idx])})")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Categorical Cross-Entropy Loss", fontsize=11)
    ax.set_title("CNN Training vs Validation Loss (EMNIST Balanced)", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_mapping: Dict[int, str],
    save_path: Path,
) -> np.ndarray:
    """Save a normalized 47x47 confusion matrix heatmap."""
    labels = [class_mapping[i] for i in range(len(class_mapping))]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_mapping))))
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(16, 13.5), dpi=150)
    sns.heatmap(
        cm_norm,
        xticklabels=labels,
        yticklabels=labels,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        square=True,
        cbar_kws={"shrink": 0.78, "label": "Normalized Recall (True Class Row)"},
        linewidths=0.15,
        linecolor="#e2e8f0",
        ax=ax,
    )
    ax.set_xlabel("Predicted Character", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Actual Character", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_title(
        "Normalized Confusion Matrix — EMNIST Balanced Test Set (18,800 Unseen Images)",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.tick_params(axis="x", rotation=0, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return cm


def save_prediction_grids(
    X_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_mapping: Dict[int, str],
    correct_path: Path,
    incorrect_path: Path,
    n_samples: int = 20,
) -> None:
    """Save grids of correctly classified and misclassified test samples."""
    rng = np.random.default_rng(42)

    correct_idx = np.where(y_true == y_pred)[0]
    wrong_idx = np.where(y_true != y_pred)[0]

    chosen_correct = rng.choice(correct_idx, size=min(n_samples, len(correct_idx)), replace=False)
    chosen_wrong = rng.choice(wrong_idx, size=min(n_samples, len(wrong_idx)), replace=False)

    def _plot_grid(indices, title, save_file, is_correct):
        rows, cols = 4, 5
        fig, axes = plt.subplots(rows, cols, figsize=(12, 9.6), dpi=140)
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
        for ax, idx in zip(axes.flat, indices):
            img = X_test[idx].squeeze(-1)
            true_ch = class_mapping[int(y_true[idx])]
            pred_ch = class_mapping[int(y_pred[idx])]
            conf = float(y_probs[idx, y_pred[idx]]) * 100.0
            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            color = "#15803d" if is_correct else "#b91c1c"
            ax.set_title(
                f"True: '{true_ch}' | Pred: '{pred_ch}'\nConf: {conf:.1f}%",
                fontsize=9.5,
                color=color,
                fontweight="bold",
            )
            ax.axis("off")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(save_file, dpi=150, bbox_inches="tight")
        plt.close(fig)

    _plot_grid(
        chosen_correct,
        "Correctly Classified Test Samples (Actual vs Predicted)",
        correct_path,
        is_correct=True,
    )
    _plot_grid(
        chosen_wrong,
        "Misclassified Test Samples (Challenging Visually Similar Pairs)",
        incorrect_path,
        is_correct=False,
    )


def export_test_samples(
    X_test: np.ndarray,
    y_test_int: np.ndarray,
    class_mapping: Dict[int, str],
    out_dir: Path,
) -> list[dict]:
    """
    Save real unseen test character PNG images (both dark-on-white paper style
    and white-on-black EMNIST style) for testing `src/prediction.py` and `app.py`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale files if re-running
    for old_file in out_dir.glob("*.png"):
        old_file.unlink()

    inv_map = {v: k for k, v in class_mapping.items()}
    desired_chars = [
        ("0", "digit_0"),
        ("3", "digit_3"),
        ("7", "digit_7"),
        ("A", "upper_A"),
        ("B", "upper_B"),
        ("G", "upper_G"),
        ("R", "upper_R"),
        ("a", "lower_a"),
        ("e", "lower_e"),
        ("t", "lower_t"),
    ]
    manifest = []
    for i, (ch, tag) in enumerate(desired_chars):
        cls_id = inv_map[ch]
        idx = int(np.where(y_test_int == cls_id)[0][0])
        img_arr = (X_test[idx].squeeze(-1) * 255.0).clip(0, 255).astype(np.uint8)

        # Save white-background (ink on paper) enlarged 140x140 versions for most samples
        # and native 28x28 white-on-black for two samples to exercise both code paths
        if i % 5 == 0:
            filename = f"sample_{tag}_emnist28.png"
            pil_img = Image.fromarray(img_arr, mode="L")
            style = "white_on_black_28x28"
        else:
            filename = f"sample_{tag}_paper.png"
            inv_arr = 255 - img_arr
            # Add gentle padding like a scanned character on white paper
            padded = np.full((140, 140), 255, dtype=np.uint8)
            resized = np.asarray(
                Image.fromarray(inv_arr, mode="L").resize((96, 96), Image.Resampling.BICUBIC)
            )
            padded[22:118, 22:118] = resized
            pil_img = Image.fromarray(padded, mode="L")
            style = "dark_on_white_140x140"

        dest = out_dir / filename
        pil_img.save(dest)
        manifest.append(
            {
                "filename": filename,
                "true_label": ch,
                "true_class_id": int(cls_id),
                "style": style,
            }
        )

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate EMNIST Balanced CNN.")
    parser.add_argument("--work-dir", default=str(PROJECT_ROOT), help="Root directory for dataset, models, outputs, and test_samples.")
    parser.add_argument("--epochs", type=int, default=18, help="Maximum number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split fraction from training set.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    work_dir = Path(args.work_dir).resolve()
    dataset_dir = work_dir / "dataset"
    models_dir = work_dir / "models"
    outputs_dir = work_dir / "outputs"
    test_samples_dir = work_dir / "test_samples"

    model_path = models_dir / "handwritten_cnn_model.keras"
    mapping_path = models_dir / "class_mapping.json"
    config_path = models_dir / "preprocessing_config.json"

    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    test_samples_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Handwritten Character Recognition using CNN (EMNIST Balanced)")
    print("=" * 70)
    print(f"TensorFlow version : {tf.__version__}")
    print(f"Work directory     : {work_dir}")
    devices = [f"{d.device_type}:{d.name}" for d in tf.config.list_physical_devices()]
    print(f"Compute devices    : {devices}")

    # 1. Load raw EMNIST Balanced dataset
    print("\n[1/7] Loading EMNIST Balanced dataset ...")
    X_train_raw, y_train_all, X_test_raw, y_test_int, class_mapping = load_emnist_balanced(
        dataset_dir, auto_download=True
    )
    num_classes = len(class_mapping)
    print(f"      Raw train images : {X_train_raw.shape} ({X_train_raw.dtype})")
    print(f"      Raw test images  : {X_test_raw.shape} ({X_test_raw.dtype})")
    print(f"      Number of classes: {num_classes}")
    print(f"      Characters       : {' '.join(class_mapping.values())}")

    # 2. Generate EDA visualizations before training
    print("\n[2/7] Generating Exploratory Data Analysis visualizations ...")
    save_sample_images_grid(
        X_train_raw, y_train_all, class_mapping, outputs_dir / "sample_images.png"
    )
    dist_df = save_class_distribution_plot(
        y_train_all, y_test_int, class_mapping, outputs_dir / "class_distribution.png"
    )
    dist_df.to_csv(outputs_dir / "class_distribution.csv", index=False)
    save_preprocessing_comparison(
        X_train_raw, y_train_all, class_mapping, outputs_dir / "preprocessing_comparison.png"
    )

    # 3. Preprocess dataset (orientation fix, normalize, reshape, split, one-hot)
    print("\n[3/7] Preprocessing dataset (no test leakage) ...")
    data = preprocess_dataset(
        X_train_raw,
        y_train_all,
        X_test_raw,
        y_test_int,
        num_classes=num_classes,
        val_split=args.val_split,
        random_state=args.seed,
    )
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    config = data["config"]

    print(f"      X_train: {X_train.shape} | y_train: {y_train.shape}")
    print(f"      X_val  : {X_val.shape} | y_val  : {y_val.shape}")
    print(f"      X_test : {X_test.shape} | y_test : {y_test.shape}")

    save_class_mapping(class_mapping, mapping_path)
    save_preprocessing_config(config, config_path)

    # 4. Build CNN model
    print("\n[4/7] Building CNN model ...")
    model = build_cnn_model(
        input_shape=(28, 28, 1),
        num_classes=num_classes,
        learning_rate=args.learning_rate,
    )
    total_params = int(model.count_params())
    trainable_params = int(
        sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    )
    print(f"      Total parameters    : {total_params:,}")
    print(f"      Trainable parameters: {trainable_params:,}")

    callbacks = get_training_callbacks(
        model_path=str(model_path),
        early_stop_patience=5,
        lr_patience=2,
        min_lr=1e-5,
    )

    # 5. Train CNN model
    print(f"\n[5/7] Training for up to {args.epochs} epochs (batch_size={args.batch_size}) ...")
    start_time = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.perf_counter() - start_time
    print(f"      Training completed in {train_seconds / 60.0:.2f} minutes.")

    history_df = pd.DataFrame(history.history)
    history_df.insert(0, "epoch", np.arange(1, len(history_df) + 1))
    history_df.to_csv(outputs_dir / "training_history.csv", index=False)

    save_training_curves(
        history_df,
        outputs_dir / "accuracy_graph.png",
        outputs_dir / "loss_graph.png",
    )

    # 6. Reload best saved model and evaluate on unseen test data
    print("\n[6/7] Reloading best saved .keras model and evaluating on unseen test set ...")
    best_model = keras.models.load_model(model_path)
    test_loss, test_acc = best_model.evaluate(X_test, y_test, batch_size=256, verbose=0)
    y_probs = best_model.predict(X_test, batch_size=256, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    target_names = [class_mapping[i] for i in range(num_classes)]
    report_text = classification_report(
        y_test_int, y_pred, target_names=target_names, digits=4
    )
    report_dict = classification_report(
        y_test_int, y_pred, target_names=target_names, output_dict=True
    )

    with open(outputs_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)
    pd.DataFrame(report_dict).T.to_csv(outputs_dir / "classification_report.csv")

    cm = save_confusion_matrix_plot(
        y_test_int, y_pred, class_mapping, outputs_dir / "confusion_matrix.png"
    )
    save_prediction_grids(
        X_test,
        y_test_int,
        y_pred,
        y_probs,
        class_mapping,
        outputs_dir / "prediction_examples.png",
        outputs_dir / "misclassified_examples.png",
    )

    # Identify top-10 most confused pairs (excluding diagonal)
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    confused_pairs = []
    flat_order = np.argsort(cm_off.ravel())[::-1][:10]
    for flat_idx in flat_order:
        r, c = divmod(int(flat_idx), num_classes)
        count = int(cm_off[r, c])
        if count == 0:
            break
        confused_pairs.append(
            {
                "actual": class_mapping[r],
                "predicted": class_mapping[c],
                "count": count,
            }
        )

    best_epoch_idx = int(history_df["val_accuracy"].idxmax())
    metrics_summary = {
        "dataset": "EMNIST Balanced",
        "num_classes": num_classes,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "total_images": int(len(X_train_raw) + len(X_test_raw)),
        "epochs_trained": int(len(history_df)),
        "best_epoch": int(history_df["epoch"].iloc[best_epoch_idx]),
        "best_val_accuracy": round(float(history_df["val_accuracy"].iloc[best_epoch_idx]), 6),
        "best_val_loss": round(float(history_df["val_loss"].min()), 6),
        "test_accuracy": round(float(test_acc), 6),
        "test_accuracy_pct": round(float(test_acc) * 100.0, 2),
        "test_loss": round(float(test_loss), 6),
        "macro_precision": round(float(report_dict["macro avg"]["precision"]), 6),
        "macro_recall": round(float(report_dict["macro avg"]["recall"]), 6),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 6),
        "weighted_precision": round(float(report_dict["weighted avg"]["precision"]), 6),
        "weighted_recall": round(float(report_dict["weighted avg"]["recall"]), 6),
        "weighted_f1": round(float(report_dict["weighted avg"]["f1-score"]), 6),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "training_time_seconds": round(float(train_seconds), 2),
        "top_confused_pairs": confused_pairs,
        "tensorflow_version": tf.__version__,
        "model_path": "models/handwritten_cnn_model.keras",
        "model_size_mb": round(model_path.stat().st_size / 1e6, 2),
    }

    with open(outputs_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"      Test Loss          : {test_loss:.4f}")
    print(f"      Test Accuracy      : {test_acc * 100:.2f}%")
    print(f"      Macro Precision    : {report_dict['macro avg']['precision'] * 100:.2f}%")
    print(f"      Macro Recall       : {report_dict['macro avg']['recall'] * 100:.2f}%")
    print(f"      Macro F1-Score     : {report_dict['macro avg']['f1-score'] * 100:.2f}%")
    print(f"      Saved Model Size   : {metrics_summary['model_size_mb']:.2f} MB")

    # 7. Export real test sample PNGs and verify prediction module end-to-end
    print("\n[7/7] Exporting test sample images and verifying prediction pipeline ...")
    manifest = export_test_samples(X_test, y_test_int, class_mapping, test_samples_dir)
    sample_item = manifest[3]  # 'A'
    sample_result = predict_character(
        test_samples_dir / sample_item["filename"],
        model=best_model,
        class_mapping=class_mapping,
        config=config,
    )
    fig = visualize_prediction(
        sample_result,
        save_path=outputs_dir / "sample_prediction.png",
        true_label=sample_item["true_label"],
    )
    plt.close(fig)
    print(
        f"      Sample check '{sample_item['filename']}': "
        f"true='{sample_item['true_label']}', pred='{sample_result['predicted_label']}', "
        f"conf={sample_result['confidence_pct']:.2f}%"
    )
    print("\n[DONE] All training, evaluation, saving, and visualization steps completed!")


if __name__ == "__main__":
    main()
