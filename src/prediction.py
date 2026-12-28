"""
Inference and visualization utilities for handwritten character prediction.

Loads the saved `.keras` CNN model along with `class_mapping.json` and
`preprocessing_config.json` so predictions can be run without retraining.

Usage from command line:
    python -m src.prediction test_samples/sample_A.png --save outputs/sample_prediction.png
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Safe default for CLI/headless environments; notebooks override cleanly
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tensorflow import keras

from .preprocessing import (
    PROJECT_ROOT,
    load_class_mapping_json,
    load_preprocessing_config,
    preprocess_custom_image,
)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "handwritten_cnn_model.keras"
DEFAULT_MAPPING_PATH = PROJECT_ROOT / "models" / "class_mapping.json"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "models" / "preprocessing_config.json"


def load_artifacts(
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    mapping_path: Union[str, Path] = DEFAULT_MAPPING_PATH,
    config_path: Union[str, Path] = DEFAULT_CONFIG_PATH,
) -> Tuple[keras.Model, Dict[int, str], Dict[str, Any]]:
    """
    Load the trained Keras model, class-label mapping, and preprocessing config.
    """
    model_path = Path(model_path)
    mapping_path = Path(mapping_path)
    config_path = Path(config_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run `python -m src.train` first."
        )
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Class mapping not found at {mapping_path}.")
    if not config_path.is_file():
        raise FileNotFoundError(f"Preprocessing config not found at {config_path}.")

    model = keras.models.load_model(model_path)
    class_mapping = load_class_mapping_json(mapping_path)
    config = load_preprocessing_config(config_path)
    return model, class_mapping, config


def predict_character(
    image_input: Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray],
    model: Optional[keras.Model] = None,
    class_mapping: Optional[Dict[int, str]] = None,
    config: Optional[Dict[str, Any]] = None,
    top_k: int = 5,
    auto_invert: bool = True,
) -> Dict[str, Any]:
    """
    Preprocess an image, run CNN inference, and return the predicted character + confidence.

    Args:
        image_input: File path, bytes, BytesIO, PIL Image, or NumPy array.
        model: Pre-loaded Keras model (loaded from disk if None).
        class_mapping: Dict mapping integer class index -> character string.
        config: Preprocessing configuration dict.
        top_k: Number of top predictions to return.
        auto_invert: Automatically invert dark-ink-on-light-background images.

    Returns:
        Dictionary with keys:
            - predicted_label (str)
            - predicted_class_id (int)
            - confidence (float, in [0, 1])
            - confidence_pct (float, in [0, 100])
            - top_k (list of dicts: class_id, label, probability, probability_pct)
            - preprocessed_image (2D float32 array in [0, 1], shape 28x28)
            - original_image (PIL Image)
            - preprocess_info (dict of preprocessing metadata)
    """
    if model is None or class_mapping is None or config is None:
        loaded_model, loaded_mapping, loaded_config = load_artifacts()
        model = model or loaded_model
        class_mapping = class_mapping or loaded_mapping
        config = config or loaded_config

    target_size = int(config.get("image_height", 28))
    box_size = int(config.get("custom_image_box_size", 20))
    use_com = config.get("custom_image_centering", "center_of_mass") == "center_of_mass"

    # Keep a copy of the original image for display
    if isinstance(image_input, (str, Path)):
        original_pil = Image.open(image_input).copy()
    elif isinstance(image_input, bytes):
        original_pil = Image.open(io.BytesIO(image_input)).copy()
    elif isinstance(image_input, io.BytesIO):
        image_input.seek(0)
        original_pil = Image.open(image_input).copy()
    elif isinstance(image_input, Image.Image):
        original_pil = image_input.copy()
    else:
        arr = np.asarray(image_input)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr.squeeze(-1)
        if arr.dtype != np.uint8:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8) if arr.max() <= 1.0 else arr.clip(0, 255).astype(np.uint8)
        original_pil = Image.fromarray(arr)

    cnn_input, preview_28x28, metadata = preprocess_custom_image(
        image_input=image_input,
        target_size=target_size,
        box_size=box_size,
        auto_invert=auto_invert,
        center_of_mass=use_com,
    )

    probs = model.predict(cnn_input, verbose=0)[0]
    k = max(1, min(top_k, len(probs)))
    top_indices = np.argsort(probs)[::-1][:k]

    top_predictions: List[Dict[str, Any]] = [
        {
            "class_id": int(idx),
            "label": class_mapping[int(idx)],
            "probability": float(probs[idx]),
            "probability_pct": round(float(probs[idx]) * 100.0, 2),
        }
        for idx in top_indices
    ]

    best = top_predictions[0]
    return {
        "predicted_label": best["label"],
        "predicted_class_id": best["class_id"],
        "confidence": best["probability"],
        "confidence_pct": best["probability_pct"],
        "top_k": top_predictions,
        "preprocessed_image": preview_28x28,
        "original_image": original_pil,
        "preprocess_info": metadata,
    }


def visualize_prediction(
    result: Dict[str, Any],
    save_path: Optional[Union[str, Path]] = None,
    true_label: Optional[str] = None,
) -> plt.Figure:
    """
    Create a clean 3-panel figure: original input, preprocessed 28x28 image,
    and top-K confidence bar chart.
    """
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=140)

    # Panel 1: Original input image
    axes[0].imshow(result["original_image"], cmap="gray")
    title0 = "Input Image"
    if true_label is not None:
        title0 += f" (True: '{true_label}')"
    axes[0].set_title(title0, fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # Panel 2: Preprocessed 28x28 tensor seen by CNN
    axes[1].imshow(result["preprocessed_image"], cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title(
        f"Preprocessed 28×28\nPred: '{result['predicted_label']}' ({result['confidence_pct']:.2f}%)",
        fontsize=11,
        fontweight="bold",
        color="#1f7a1f" if (true_label is None or result["predicted_label"] == true_label) else "#b91c1c",
    )
    axes[1].axis("off")

    # Panel 3: Top-K probability chart
    top_k = result["top_k"][::-1]
    labels = [f"'{item['label']}' (id {item['class_id']})" for item in top_k]
    pcts = [item["probability_pct"] for item in top_k]
    colors = ["#94a3b8"] * (len(top_k) - 1) + ["#2563eb"]

    bars = axes[2].barh(labels, pcts, color=colors, edgecolor="none")
    axes[2].set_xlim(0, 112)
    axes[2].set_xlabel("Confidence (%)", fontsize=10)
    axes[2].set_title(f"Top-{len(top_k)} Predictions", fontsize=11, fontweight="bold")
    axes[2].grid(axis="x", linestyle="--", alpha=0.4)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    for bar, pct in zip(bars, pcts):
        axes[2].text(
            pct + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        png_bytes = buf.getvalue()
        try:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_bytes(png_bytes)
        except OSError as exc:
            raise OSError(
                f"Could not write prediction image to '{save_path}'. "
                "If this folder is inside OneDrive or protected by Windows Controlled Folder Access, "
                "try saving to a path outside OneDrive (e.g., --save C:/Temp/sample_prediction.png) "
                "or moving the project outside OneDrive\\Documents."
            ) from exc
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict a handwritten character from an image using the trained CNN."
    )
    parser.add_argument("image_path", help="Path to a handwritten character image (PNG/JPG/etc.)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to saved .keras model")
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING_PATH), help="Path to class_mapping.json")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to preprocessing_config.json")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions to display")
    parser.add_argument("--no-invert", action="store_true", help="Disable automatic background inversion")
    parser.add_argument("--save", default=None, help="Optional path to save visualization PNG")
    args = parser.parse_args()

    model, class_mapping, config = load_artifacts(args.model, args.mapping, args.config)
    result = predict_character(
        args.image_path,
        model=model,
        class_mapping=class_mapping,
        config=config,
        top_k=args.top_k,
        auto_invert=not args.no_invert,
    )

    print(f"\nImage: {args.image_path}")
    print(f"Predicted Character: '{result['predicted_label']}' (class ID {result['predicted_class_id']})")
    print(f"Confidence:          {result['confidence_pct']:.2f}%")
    print(f"Preprocessing Info:  {result['preprocess_info']}")
    print(f"\nTop-{args.top_k} Predictions:")
    for rank, item in enumerate(result["top_k"], start=1):
        print(f"  {rank}. '{item['label']}' (id {item['class_id']:2d}) -> {item['probability_pct']:6.2f}%")

    if args.save:
        fig = visualize_prediction(result, save_path=args.save)
        plt.close(fig)
        print(f"\nSaved prediction visualization to: {args.save}")


if __name__ == "__main__":
    main()
