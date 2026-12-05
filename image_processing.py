"""
Module A: Camera and Image Input Processing.

Handles safe image loading, validation, resizing, MobileNetV2 preprocessing,
and safe OpenCV webcam capture without crashing when a camera is unavailable.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Tuple, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from config import IMAGE_SIZE


def validate_and_load_image(source: Union[str, Path, bytes, io.BytesIO, np.ndarray, Any]) -> np.ndarray:
    """
    Load an image from a file path, bytes, file-like object (e.g. Streamlit upload),
    or NumPy array, and return it as a validated RGB uint8 NumPy array (H, W, 3).

    Raises ValueError with a clear message if the input is invalid or corrupted.
    """
    if source is None:
        raise ValueError("No image was provided.")

    if isinstance(source, np.ndarray):
        if source.size == 0 or source.ndim not in (2, 3):
            raise ValueError("Provided image array is empty or has invalid dimensions.")
        if source.ndim == 2:
            return cv2.cvtColor(source.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        if source.shape[2] == 4:
            return cv2.cvtColor(source.astype(np.uint8), cv2.COLOR_RGBA2RGB)
        if source.shape[2] == 3:
            return source.astype(np.uint8)
        raise ValueError(f"Unsupported number of image channels: {source.shape[2]}")

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ValueError(f"Image file not found: {path}")
            pil_image = Image.open(path)
        elif isinstance(source, bytes):
            pil_image = Image.open(io.BytesIO(source))
        elif hasattr(source, "read"):
            # Supports Streamlit UploadedFile and BytesIO
            if hasattr(source, "seek"):
                source.seek(0)
            raw_bytes = source.read()
            if not raw_bytes:
                raise ValueError("Uploaded image file is empty.")
            pil_image = Image.open(io.BytesIO(raw_bytes))
        else:
            raise ValueError(f"Unsupported image input type: {type(source).__name__}")

        pil_image = pil_image.convert("RGB")
        image_rgb = np.array(pil_image, dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ValueError("The selected file is not a valid or supported image.") from exc
    except OSError as exc:
        raise ValueError(f"Could not read image file: {exc}") from exc

    if image_rgb.size == 0 or image_rgb.shape[0] < 8 or image_rgb.shape[1] < 8:
        raise ValueError("Image dimensions are too small or empty.")

    return image_rgb


def preprocess_for_mobilenet(
    image_rgb: np.ndarray,
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resize an RGB image to MobileNetV2 dimensions and normalize pixel values.

    Returns:
        model_input: float32 NumPy array of shape (1, H, W, 3) scaled to [-1.0, 1.0]
                     (matching tf.keras.applications.mobilenet_v2.preprocess_input).
        preview_rgb: uint8 NumPy array of shape (H, W, 3) for dashboard preview.
    """
    validated = validate_and_load_image(image_rgb)
    target_w, target_h = target_size

    interpolation = (
        cv2.INTER_AREA
        if validated.shape[0] > target_h and validated.shape[1] > target_w
        else cv2.INTER_LINEAR
    )
    resized_rgb = cv2.resize(validated, (target_w, target_h), interpolation=interpolation)

    # MobileNetV2 standard preprocessing: scale [0, 255] -> [-1.0, 1.0]
    normalized = (resized_rgb.astype(np.float32) / 127.5) - 1.0
    model_input = np.expand_dims(normalized, axis=0)
    return model_input, resized_rgb


def capture_frame_from_camera(camera_index: int = 0) -> Tuple[bool, np.ndarray | None, str]:
    """
    Safely capture a single RGB frame from a connected webcam using OpenCV.

    Returns:
        (success, frame_rgb, status_message)
    """
    cap = None
    try:
        # CAP_DSHOW avoids slow camera initialization warnings on Windows when available
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        cap = cv2.VideoCapture(camera_index, backend)
        if not cap or not cap.isOpened():
            # Fallback to default backend if DirectShow did not open
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(camera_index)

        if not cap or not cap.isOpened():
            return (
                False,
                None,
                f"Camera (index {camera_index}) is unavailable or already in use. "
                "You can still upload an image or use the Streamlit camera widget.",
            )

        # Read a couple of frames so auto-exposure settles on laptop webcams
        frame = None
        ret = False
        for _ in range(3):
            ret, frame = cap.read()

        if not ret or frame is None or frame.size == 0:
            return (
                False,
                None,
                "Camera opened, but failed to capture a valid frame. Try again or upload an image.",
            )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return True, frame_rgb, "Camera frame captured successfully."
    except Exception as exc:
        return False, None, f"Camera error: {exc}"
    finally:
        if cap is not None:
            cap.release()


def compute_image_diagnostics(image_rgb: np.ndarray) -> dict:
    """
    Compute simple RGB visual statistics for engineering diagnostics in the UI.
    Note: These are descriptive pixel statistics only, NOT AI classification.
    """
    validated = validate_and_load_image(image_rgb)
    mean_channels = validated.mean(axis=(0, 1))
    return {
        "width": int(validated.shape[1]),
        "height": int(validated.shape[0]),
        "mean_r": round(float(mean_channels[0]), 1),
        "mean_g": round(float(mean_channels[1]), 1),
        "mean_b": round(float(mean_channels[2]), 1),
    }
