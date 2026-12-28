"""
Interactive Streamlit testing interface for Handwritten Character Recognition (CNN).

Run from the project root:
    streamlit run app.py

Features:
    - Upload any handwritten character image (PNG, JPG, JPEG, BMP, WEBP).
    - Pick from real unseen EMNIST Balanced test samples included in test_samples/.
    - Toggle automatic polarity inversion (dark ink on white paper <-> white on black).
    - Inspect the exact preprocessed 28x28 grayscale input passed into the CNN.
    - View predicted character, confidence score, and interactive top-5 confidence chart.
    - Browse saved training/evaluation metrics and visualizations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from src.prediction import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MAPPING_PATH,
    DEFAULT_MODEL_PATH,
    load_artifacts,
    predict_character,
)
from src.preprocessing import PROJECT_ROOT

TEST_SAMPLES_DIR = PROJECT_ROOT / "test_samples"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="Handwritten Character Recognition — CNN",
    page_icon=":material/draw:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading trained CNN model and class mapping...")
def cached_load_artifacts():
    """Load the saved Keras model, class mapping, and preprocessing config once."""
    return load_artifacts(
        model_path=DEFAULT_MODEL_PATH,
        mapping_path=DEFAULT_MAPPING_PATH,
        config_path=DEFAULT_CONFIG_PATH,
    )


@st.cache_data
def load_json_if_exists(path_str: str) -> Optional[Dict[str, Any]]:
    path = Path(path_str)
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def list_test_samples() -> List[Dict[str, Any]]:
    manifest_path = TEST_SAMPLES_DIR / "manifest.json"
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        return [
            item
            for item in items
            if (TEST_SAMPLES_DIR / item["filename"]).is_file()
        ]
    return [
        {"filename": p.name, "true_label": None, "style": "image"}
        for p in sorted(TEST_SAMPLES_DIR.glob("*.png"))
    ]


st.title(":material/draw: Handwritten character recognition")
st.caption(
    "Convolutional Neural Network (CNN) trained on the official NIST EMNIST Balanced dataset "
    "(47 classes: digits 0–9, uppercase A–Z, and 11 distinct lowercase letters)."
)

# Sidebar overview and controls
with st.sidebar:
    st.header("Inference settings")
    auto_invert = st.toggle(
        "Auto-invert light background",
        value=True,
        help="Automatically converts dark ink on white paper to EMNIST's white-on-black format.",
    )
    top_k = st.slider(
        "Top predictions to display",
        min_value=3,
        max_value=10,
        value=5,
    )

    metrics = load_json_if_exists(str(OUTPUTS_DIR / "evaluation_metrics.json"))
    if metrics:
        st.divider()
        st.subheader("Model snapshot")
        st.metric("Test accuracy", f"{metrics['test_accuracy_pct']:.2f}%")
        st.metric("Test loss", f"{metrics['test_loss']:.4f}")
        st.metric("Classes", str(metrics["num_classes"]))
        st.caption(
            f"Best epoch: {metrics['best_epoch']} of {metrics['epochs_trained']} · "
            f"Size: {metrics['model_size_mb']:.2f} MB"
        )

# Verify model artifacts exist before running inference UI
try:
    model, class_mapping, config = cached_load_artifacts()
except FileNotFoundError as exc:
    st.error(
        f"Model artifacts are not available yet. Run `python -m src.train` to train and save the model.\n\nDetails: {exc}",
        title="Trained model not found",
    )
    st.stop()

# Navigation tabs (guarded via segmented control to avoid executing hidden expensive bodies)
view = st.segmented_control(
    "Workspace view",
    options=["Predict character", "Model evaluation"],
    default="Predict character",
    label_visibility="collapsed",
)

if view == "Predict character":
    source_mode = st.segmented_control(
        "Image source",
        options=["Upload image", "Use sample image"],
        default="Upload image",
    )

    image_bytes: Optional[bytes] = None
    source_caption: str = ""
    true_label: Optional[str] = None

    if source_mode == "Upload image":
        uploaded = st.file_uploader(
            "Upload a handwritten character image (PNG, JPG, JPEG, BMP, WEBP)",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
        )
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            source_caption = uploaded.name
    else:
        samples = list_test_samples()
        if not samples:
            st.warning(
                "No sample images were found in `test_samples/`. Upload an image instead or run `python -m src.train`.",
                title="Sample folder is empty",
            )
        else:
            options = [
                f"{item['filename']} (True: '{item['true_label']}')"
                if item.get("true_label") is not None
                else item["filename"]
                for item in samples
            ]
            selected_idx = st.selectbox(
                "Choose a real unseen test sample",
                options=range(len(samples)),
                format_func=lambda idx: options[idx],
            )
            chosen = samples[selected_idx]
            image_path = TEST_SAMPLES_DIR / chosen["filename"]
            image_bytes = image_path.read_bytes()
            source_caption = chosen["filename"]
            true_label = chosen.get("true_label")

    if image_bytes is None:
        st.info(
            "Upload a single handwritten digit or letter image, or switch to **Use sample image** "
            "to try real unseen examples from the EMNIST Balanced test set.",
            title="Waiting for an image",
        )
    else:
        result = predict_character(
            image_bytes,
            model=model,
            class_mapping=class_mapping,
            config=config,
            top_k=top_k,
            auto_invert=auto_invert,
        )

        # Summary KPI row
        kpi1, kpi2, kpi3 = st.columns(3)
        with kpi1:
            st.metric(
                "Predicted character",
                f"'{result['predicted_label']}'",
                delta=(
                    f"Matches true '{true_label}'"
                    if true_label is not None and result["predicted_label"] == true_label
                    else (f"True label: '{true_label}'" if true_label is not None else None)
                ),
            )
        with kpi2:
            st.metric("Confidence", f"{result['confidence_pct']:.2f}%")
        with kpi3:
            st.metric("Class index", str(result["predicted_class_id"]))

        st.divider()

        col_orig, col_proc, col_chart = st.columns([1, 1, 1.8])
        with col_orig:
            with st.container(border=True):
                st.subheader("Original input")
                st.image(
                    result["original_image"],
                    caption=source_caption,
                    alt=f"Uploaded handwritten character image {source_caption}",
                    width="stretch",
                )
        with col_proc:
            with st.container(border=True):
                st.subheader("Preprocessed 28×28")
                preview_u8 = (result["preprocessed_image"] * 255.0).clip(0, 255).astype("uint8")
                st.image(
                    preview_u8,
                    caption="White-on-black tensor passed to CNN",
                    alt="Preprocessed 28 by 28 white-on-black grayscale image fed into the CNN",
                    width="stretch",
                )
                info = result["preprocess_info"]
                st.caption(
                    f"Auto-inverted: {'Yes' if info['inverted_polarity'] else 'No'} · "
                    f"Original: {info['original_size'][0]}×{info['original_size'][1]}"
                )
        with col_chart:
            with st.container(border=True):
                st.subheader(f"Top-{len(result['top_k'])} class probabilities")
                chart_df = pd.DataFrame(
                    [
                        {
                            "character": f"'{item['label']}' (id {item['class_id']})",
                            "confidence": item["probability_pct"],
                        }
                        for item in result["top_k"][::-1]
                    ]
                )
                chart_height = max(240, 48 + 34 * len(chart_df))
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "grid": {"left": 100, "right": 48, "top": 12, "bottom": 30},
                        "dataset": {"source": chart_df},
                        "xAxis": {"type": "value", "min": 0, "max": 100, "name": "%"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "confidence", "y": "character"},
                                "label": {"show": True, "position": "right", "formatter": "{@confidence}%"},
                            }
                        ],
                    },
                    height=chart_height,
                    alt=(
                        f"Top {len(result['top_k'])} predictions led by "
                        f"character {result['predicted_label']} at {result['confidence_pct']:.2f} percent confidence"
                    ),
                )

else:
    metrics = load_json_if_exists(str(OUTPUTS_DIR / "evaluation_metrics.json"))
    if not metrics:
        st.warning(
            "Evaluation artifacts were not found in `outputs/`. Run `python -m src.train` to generate them.",
            title="No evaluation outputs found",
        )
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test accuracy", f"{metrics['test_accuracy_pct']:.2f}%")
        m2.metric("Macro F1-score", f"{metrics['macro_f1'] * 100:.2f}%")
        m3.metric("Test loss", f"{metrics['test_loss']:.4f}")
        m4.metric("Test images", f"{metrics['test_samples']:,}")

        st.divider()

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            acc_path = OUTPUTS_DIR / "accuracy_graph.png"
            if acc_path.is_file():
                st.image(
                    str(acc_path),
                    caption="Training vs validation accuracy across epochs",
                    alt="Line plot of CNN training and validation accuracy by epoch",
                    width="stretch",
                )
        with chart_col2:
            loss_path = OUTPUTS_DIR / "loss_graph.png"
            if loss_path.is_file():
                st.image(
                    str(loss_path),
                    caption="Training vs validation cross-entropy loss across epochs",
                    alt="Line plot of CNN training and validation categorical cross-entropy loss by epoch",
                    width="stretch",
                )

        cm_path = OUTPUTS_DIR / "confusion_matrix.png"
        if cm_path.is_file():
            st.image(
                str(cm_path),
                caption="Normalized confusion matrix on 18,800 unseen test images",
                alt="47 by 47 normalized confusion matrix heatmap showing strong diagonal recall across EMNIST Balanced classes",
                width="stretch",
            )

        report_csv = OUTPUTS_DIR / "classification_report.csv"
        if report_csv.is_file():
            st.subheader("Per-class classification report")
            report_df = pd.read_csv(report_csv, index_col=0).reset_index()
            report_df = report_df.rename(columns={"index": "Class"})
            st.dataframe(
                report_df,
                hide_index=True,
                width="stretch",
                alt="Per-class precision, recall, F1-score, and support on the EMNIST Balanced test set",
            )
