"""
Data loading and preprocessing utilities for Handwritten Character Recognition.

Primary dataset:
    EMNIST Balanced (47 classes: digits 0-9, uppercase A-Z, and 11 distinct
    lowercase letters: a, b, d, e, f, g, h, n, q, r, t).

Official source:
    Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017).
    EMNIST: An extension of MNIST to handwritten letters.
    https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip

Important note on orientation:
    Raw EMNIST IDX images are stored transposed relative to upright reading
    order (effectively rotated 90 degrees counter-clockwise and flipped
    vertically). Applying a 2D transpose (`image.T`) restores upright orientation
    for every image in the dataset.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import struct
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
import requests
from PIL import Image, ImageOps
from scipy import ndimage
from sklearn.model_selection import train_test_split

# Project-level defaults (resolved relative to repo root so scripts work from anywhere)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_SPLIT = "balanced"
IMAGE_SIZE = 28

EMNIST_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
EMNIST_MIRROR_URL = "https://www.itl.nist.gov/iaui/vip/cs_links/EMNIST/gzip.zip"

BALANCED_FILES = {
    "train_images": "emnist-balanced-train-images-idx3-ubyte.gz",
    "train_labels": "emnist-balanced-train-labels-idx1-ubyte.gz",
    "test_images": "emnist-balanced-test-images-idx3-ubyte.gz",
    "test_labels": "emnist-balanced-test-labels-idx1-ubyte.gz",
    "mapping": "emnist-balanced-mapping.txt",
}


def _dataset_files_exist(dataset_dir: Path) -> bool:
    """Return True when all five required EMNIST Balanced files are present."""
    return all((dataset_dir / fname).is_file() for fname in BALANCED_FILES.values())


def download_emnist_balanced(
    dataset_dir: Union[str, Path] = DEFAULT_DATASET_DIR,
    force: bool = False,
) -> Path:
    """
    Download the official NIST EMNIST archive and extract only the Balanced split.

    Keeping only the 5 compressed Balanced split files (~50 MB total) avoids
    cluttering disk space with unused splits while preserving the exact official
    NIST binary files.
    """
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    if not force and _dataset_files_exist(dataset_dir):
        print(f"[INFO] EMNIST Balanced files already present in: {dataset_dir}")
        return dataset_dir

    zip_path = dataset_dir / "emnist_gzip.zip"
    headers = {"User-Agent": "Mozilla/5.0"}

    last_error = None
    for url in (EMNIST_URL, EMNIST_MIRROR_URL):
        try:
            print(f"[INFO] Downloading EMNIST archive from {url} ...")
            with requests.get(url, headers=headers, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("content-length", 0))
                downloaded = 0
                last_reported_pct = -10
                with open(zip_path, "wb") as out_file:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            out_file.write(chunk)
                            downloaded += len(chunk)
                            if total_bytes > 0:
                                pct = int(downloaded * 100 / total_bytes)
                                if pct >= last_reported_pct + 10:
                                    print(
                                        f"       {pct:3d}% ({downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} MB)",
                                        flush=True,
                                    )
                                    last_reported_pct = pct
            last_error = None
            break
        except Exception as exc:  # pragma: no cover - network fallback
            last_error = exc
            print(f"[WARN] Download failed from {url}: {exc}")

    if last_error is not None:
        raise RuntimeError(f"Could not download EMNIST dataset: {last_error}")

    print("[INFO] Extracting EMNIST Balanced files ...")
    with zipfile.ZipFile(zip_path, "r") as archive:
        for fname in BALANCED_FILES.values():
            member_name = f"gzip/{fname}"
            dest_path = dataset_dir / fname
            with archive.open(member_name) as src, open(dest_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"       Extracted {fname} ({dest_path.stat().st_size / 1e6:.2f} MB)")

    if zip_path.exists():
        zip_path.unlink()
        print("[INFO] Removed temporary gzip.zip archive.")

    return dataset_dir


def load_idx_images(gz_path: Union[str, Path]) -> np.ndarray:
    """
    Parse a gzip-compressed IDX3 image file into a uint8 NumPy array (N, H, W).
    """
    with gzip.open(gz_path, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(
                f"Invalid IDX3 image magic number {magic} in {gz_path} (expected 2051)."
            )
        raw = f.read()
    images = np.frombuffer(raw, dtype=np.uint8).reshape(num_images, rows, cols)
    return images.copy()


def load_idx_labels(gz_path: Union[str, Path]) -> np.ndarray:
    """
    Parse a gzip-compressed IDX1 label file into a uint8 NumPy array (N,).
    """
    with gzip.open(gz_path, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(
                f"Invalid IDX1 label magic number {magic} in {gz_path} (expected 2049)."
            )
        raw = f.read()
    labels = np.frombuffer(raw, dtype=np.uint8).reshape(num_labels)
    return labels.copy()


def load_class_mapping(mapping_path: Union[str, Path]) -> Dict[int, str]:
    """
    Read EMNIST's mapping text file (`class_index ascii_code`) into `{int: str}`.

    Example lines in `emnist-balanced-mapping.txt`:
        0 48   -> '0'
        10 65  -> 'A'
        36 97  -> 'a'
    """
    mapping: Dict[int, str] = {}
    with open(mapping_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            class_idx_str, ascii_code_str = line.split()
            mapping[int(class_idx_str)] = chr(int(ascii_code_str))
    return dict(sorted(mapping.items()))


def fix_emnist_orientation(images: np.ndarray) -> np.ndarray:
    """
    Convert raw EMNIST images from transposed column-major layout to upright layout.

    Accepts either a single 2D image `(H, W)` or a batch `(N, H, W)`.
    """
    if images.ndim == 2:
        return np.ascontiguousarray(images.T)
    if images.ndim == 3:
        return np.ascontiguousarray(np.transpose(images, (0, 2, 1)))
    raise ValueError(f"Expected 2D or 3D image array, got shape {images.shape}.")


def load_emnist_balanced(
    dataset_dir: Union[str, Path] = DEFAULT_DATASET_DIR,
    auto_download: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """
    Load the raw EMNIST Balanced dataset (before orientation fix and normalization).

    Returns:
        (X_train_raw, y_train, X_test_raw, y_test, class_mapping)
    """
    dataset_dir = Path(dataset_dir)
    if not _dataset_files_exist(dataset_dir):
        if auto_download:
            download_emnist_balanced(dataset_dir)
        else:
            raise FileNotFoundError(
                f"EMNIST Balanced files not found in {dataset_dir}. "
                "Set auto_download=True or run download_emnist_balanced()."
            )

    X_train_raw = load_idx_images(dataset_dir / BALANCED_FILES["train_images"])
    y_train = load_idx_labels(dataset_dir / BALANCED_FILES["train_labels"])
    X_test_raw = load_idx_images(dataset_dir / BALANCED_FILES["test_images"])
    y_test = load_idx_labels(dataset_dir / BALANCED_FILES["test_labels"])
    class_mapping = load_class_mapping(dataset_dir / BALANCED_FILES["mapping"])

    return X_train_raw, y_train, X_test_raw, y_test, class_mapping


def one_hot_encode(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """One-hot encode integer class labels without importing TensorFlow."""
    encoded = np.zeros((labels.shape[0], num_classes), dtype=np.float32)
    encoded[np.arange(labels.shape[0]), labels.astype(np.int64)] = 1.0
    return encoded


def preprocess_dataset(
    X_train_raw: np.ndarray,
    y_train_all: np.ndarray,
    X_test_raw: np.ndarray,
    y_test_int: np.ndarray,
    num_classes: int = 47,
    val_split: float = 0.1,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Prepare EMNIST arrays for CNN training and evaluation.

    Steps:
        1. Fix image orientation (transpose raw EMNIST images).
        2. Normalize pixel intensities from [0, 255] uint8 to [0.0, 1.0] float32.
        3. Reshape to `(N, 28, 28, 1)` to include the single grayscale channel.
        4. Split the official training set into stratified train and validation sets
           (leaving the official test set completely untouched to avoid data leakage).
        5. One-hot encode class labels for categorical cross-entropy loss.
    """
    # Step 1: Fix transposed EMNIST orientation
    X_train_oriented = fix_emnist_orientation(X_train_raw)
    X_test_oriented = fix_emnist_orientation(X_test_raw)

    # Step 2: Normalize pixels to [0, 1]
    X_train_norm = X_train_oriented.astype(np.float32) / 255.0
    X_test_norm = X_test_oriented.astype(np.float32) / 255.0

    # Step 3: Add channel dimension for Conv2D input
    X_train_norm = np.expand_dims(X_train_norm, axis=-1)
    X_test_norm = np.expand_dims(X_test_norm, axis=-1)

    # Step 4: Stratified train / validation split (no test leakage)
    X_train, X_val, y_train_int, y_val_int = train_test_split(
        X_train_norm,
        y_train_all,
        test_size=val_split,
        random_state=random_state,
        stratify=y_train_all,
    )

    # Step 5: One-hot encode labels
    y_train = one_hot_encode(y_train_int, num_classes)
    y_val = one_hot_encode(y_val_int, num_classes)
    y_test = one_hot_encode(y_test_int, num_classes)

    config = {
        "dataset": "EMNIST Balanced",
        "source_url": EMNIST_URL,
        "image_height": IMAGE_SIZE,
        "image_width": IMAGE_SIZE,
        "channels": 1,
        "num_classes": int(num_classes),
        "normalization": "divide_by_255",
        "orientation_fix": "transpose_2d",
        "background_polarity": "white_on_black",
        "val_split": float(val_split),
        "random_state": int(random_state),
        "label_encoding": "one_hot",
        "custom_image_box_size": 20,
        "custom_image_centering": "center_of_mass",
    }

    return {
        "X_train": X_train,
        "y_train": y_train,
        "y_train_int": y_train_int,
        "X_val": X_val,
        "y_val": y_val,
        "y_val_int": y_val_int,
        "X_test": X_test_norm,
        "y_test": y_test,
        "y_test_int": y_test_int,
        "config": config,
    }


def _load_pil_grayscale(image_input: Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray]) -> Image.Image:
    """Convert supported image inputs into a grayscale PIL Image (white canvas for transparency)."""
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input)
    elif isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input))
    elif isinstance(image_input, io.BytesIO):
        image_input.seek(0)
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input.copy()
    elif isinstance(image_input, np.ndarray):
        arr = image_input.copy()
        if arr.dtype != np.uint8:
            max_val = float(np.max(arr)) if arr.size else 1.0
            if max_val <= 1.0:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr.squeeze(-1)
        img = Image.fromarray(arr)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)!r}")

    # Respect EXIF phone camera rotation if present
    img = ImageOps.exif_transpose(img)

    # Composite transparent PNGs onto a white background before grayscaling
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, rgba).convert("L")
    else:
        img = img.convert("L")

    return img


def preprocess_custom_image(
    image_input: Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray],
    target_size: int = IMAGE_SIZE,
    box_size: int = 20,
    auto_invert: bool = True,
    center_of_mass: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Preprocess an external handwritten character image to match EMNIST Balanced.

    Processing pipeline (mirrors how NIST/EMNIST characters are normalized):
        1. Load image, honor EXIF orientation, composite alpha onto white, convert to grayscale.
        2. Detect whether the image is dark-ink-on-light-paper using border median intensity
           and invert if needed so the result is white stroke on black background (like EMNIST).
        3. Normalize contrast gently (skip aggressive stretching if image is already 28x28 EMNIST-like).
        4. Crop tightly to the foreground bounding box, resize preserving aspect ratio so the
           longest dimension fits inside `box_size` (20 px by default), and paste into a 28x28
           black canvas centered by center of mass (just like MNIST/EMNIST).
        5. Normalize pixel values to [0.0, 1.0] float32 and reshape to `(1, 28, 28, 1)`.

    Returns:
        (cnn_input, preview_28x28, metadata)
    """
    pil_gray = _load_pil_grayscale(image_input)
    orig_w, orig_h = pil_gray.size
    arr = np.asarray(pil_gray, dtype=np.float32)

    # Compute border median to reliably estimate background brightness
    border_pixels = np.concatenate(
        [arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]]
    )
    border_median = float(np.median(border_pixels))

    inverted = False
    if auto_invert and border_median > 127.0:
        arr = 255.0 - arr
        inverted = True

    # Already an exact 28x28 EMNIST-style image (e.g., extracted test sample)
    is_already_emnist_size = (orig_h == target_size and orig_w == target_size)

    if is_already_emnist_size:
        processed = arr.clip(0.0, 255.0)
        cropped_bbox = (0, 0, target_size, target_size)
    else:
        # Suppress uneven paper background noise using border baseline
        bg_level = float(np.percentile(
            np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]]), 75
        ))
        arr = np.clip(arr - bg_level * 0.9, 0.0, 255.0)

        max_val = float(arr.max())
        if max_val > 1e-5:
            # Stretch stroke intensity to [0, 255] while preserving anti-aliasing
            arr = (arr / max_val) * 255.0

        # Identify foreground pixels for tight bounding-box cropping
        threshold = max(30.0, float(arr.max()) * 0.2)
        mask = arr > threshold

        if np.any(mask):
            ys, xs = np.where(mask)
            y_min, y_max = int(ys.min()), int(ys.max()) + 1
            x_min, x_max = int(xs.min()), int(xs.max()) + 1
            cropped_bbox = (x_min, y_min, x_max, y_max)
            crop = arr[y_min:y_max, x_min:x_max]
        else:
            # Completely blank image fallback
            cropped_bbox = (0, 0, orig_w, orig_h)
            crop = arr

        ch, cw = crop.shape
        if ch > 0 and cw > 0 and crop.max() > 0:
            scale = box_size / float(max(ch, cw))
            new_w = max(1, int(round(cw * scale)))
            new_h = max(1, int(round(ch * scale)))
            crop_img = Image.fromarray(crop.astype(np.uint8)).resize(
                (new_w, new_h), Image.Resampling.LANCZOS
            )
            resized = np.asarray(crop_img, dtype=np.float32)

            canvas = np.zeros((target_size, target_size), dtype=np.float32)
            y_off = (target_size - new_h) // 2
            x_off = (target_size - new_w) // 2
            canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

            # Center the glyph using its center of mass (matches EMNIST construction)
            if center_of_mass and canvas.sum() > 0:
                cy, cx = ndimage.center_of_mass(canvas)
                shift_y = int(round((target_size / 2.0) - cy))
                shift_x = int(round((target_size / 2.0) - cx))
                # Clamp shift so the character is never pushed off-canvas
                shift_y = int(np.clip(shift_y, -4, 4))
                shift_x = int(np.clip(shift_x, -4, 4))
                canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)

            processed = np.clip(canvas, 0.0, 255.0)
        else:
            processed = np.zeros((target_size, target_size), dtype=np.float32)

    preview_norm = (processed / 255.0).astype(np.float32)
    cnn_input = preview_norm.reshape(1, target_size, target_size, 1)

    metadata = {
        "original_size": (orig_w, orig_h),
        "border_median_before_invert": round(border_median, 2),
        "inverted_polarity": inverted,
        "already_target_size": is_already_emnist_size,
        "cropped_bbox": cropped_bbox,
        "final_shape": list(cnn_input.shape),
    }

    return cnn_input, preview_norm, metadata


def save_class_mapping(class_mapping: Dict[int, str], path: Union[str, Path]) -> Path:
    """Save integer-to-character class mapping as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {str(k): v for k, v in sorted(class_mapping.items())}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    return path


def load_class_mapping_json(path: Union[str, Path]) -> Dict[int, str]:
    """Load integer-to-character class mapping from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(k): str(v) for k, v in data.items()}


def save_preprocessing_config(config: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Save preprocessing configuration as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    return path


def load_preprocessing_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load preprocessing configuration from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    # Quick standalone verification
    X_tr, y_tr, X_te, y_te, mapping = load_emnist_balanced()
    print(f"Loaded EMNIST Balanced: train={X_tr.shape}, test={X_te.shape}, classes={len(mapping)}")
    print("Classes:", " ".join(mapping.values()))
