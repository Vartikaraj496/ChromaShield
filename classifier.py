"""
Module B: AI Terrain Classification (MobileNetV2 Transfer Learning).

Loads a locally trained MobileNetV2 Keras model and classifies terrain images
into 'vegetation' or 'sand'. Never generates fake predictions when the trained
model is missing.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    DEFAULT_CLASS_NAMES,
    DEFAULT_MODEL_PATH,
    IMAGE_SIZE,
    MODEL_METADATA_PATH,
    TERRAIN_PROFILES,
)
from image_processing import preprocess_for_mobilenet


@dataclass
class ClassificationResult:
    """Structured result from MobileNetV2 terrain inference."""

    predicted_class: str
    display_label: str
    confidence: float
    confidence_pct: float
    probabilities: Dict[str, float]
    inference_time_ms: float


class TerrainClassifier:
    """Wrapper around a trained TensorFlow/Keras MobileNetV2 terrain model."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        metadata_path: Path | str = MODEL_METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.model = None
        self.class_names: List[str] = list(DEFAULT_CLASS_NAMES)
        self.metadata: Dict = {}
        self.is_loaded: bool = False
        self.status_message: str = "Model not loaded yet."

    def load_model(self) -> Tuple[bool, str]:
        """
        Attempt to load the trained MobileNetV2 model and its metadata JSON.
        Returns (success, human_readable_message).
        """
        if not self.model_path.exists():
            self.model = None
            self.is_loaded = False
            self.status_message = (
                f"Trained model not found at '{self.model_path}'. "
                "Add images to dataset/vegetation and dataset/sand, then run train_model.py."
            )
            return False, self.status_message

        try:
            import tensorflow as tf  # Lazy import keeps startup fast and error-safe
        except ImportError as exc:
            self.model = None
            self.is_loaded = False
            self.status_message = (
                "TensorFlow is not installed in the active Python environment. "
                f"Install dependencies with 'pip install -r requirements.txt'. ({exc})"
            )
            return False, self.status_message

        try:
            self.model = tf.keras.models.load_model(self.model_path)
            if self.metadata_path.exists():
                with self.metadata_path.open("r", encoding="utf-8") as handle:
                    self.metadata = json.load(handle)
                loaded_classes = self.metadata.get("class_names")
                if isinstance(loaded_classes, list) and len(loaded_classes) == 2:
                    self.class_names = [str(c).lower() for c in loaded_classes]
            else:
                self.metadata = {}
                self.class_names = list(DEFAULT_CLASS_NAMES)

            self.is_loaded = True
            val_acc = self.metadata.get("val_accuracy")
            acc_text = f" (Val Accuracy: {val_acc * 100:.1f}%)" if isinstance(val_acc, (int, float)) else ""
            self.status_message = f"Loaded MobileNetV2 model from {self.model_path.name}{acc_text}."
            return True, self.status_message
        except Exception as exc:
            self.model = None
            self.is_loaded = False
            self.status_message = f"Failed to load model '{self.model_path.name}': {exc}"
            return False, self.status_message

    def predict(self, image_rgb: np.ndarray) -> ClassificationResult:
        """
        Classify an RGB image into 'vegetation' or 'sand'.
        Raises RuntimeError if no trained model is loaded.
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError(
                "No trained MobileNetV2 model is loaded. "
                "Please train the model using train_model.py before running AI classification."
            )

        target_size = tuple(self.metadata.get("image_size", IMAGE_SIZE))
        model_input, _ = preprocess_for_mobilenet(image_rgb, target_size=target_size)

        start = time.perf_counter()
        raw_preds = self.model.predict(model_input, verbose=0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        probs_vector = np.asarray(raw_preds[0], dtype=np.float32).flatten()
        if probs_vector.size == 1:
            # Support binary sigmoid output if a custom 1-unit head is ever loaded
            p_pos = float(np.clip(probs_vector[0], 0.0, 1.0))
            probs_vector = np.array([1.0 - p_pos, p_pos], dtype=np.float32)

        if probs_vector.size != len(self.class_names):
            raise ValueError(
                f"Model output size ({probs_vector.size}) does not match "
                f"configured classes ({self.class_names})."
            )

        # Normalize in case logits or slight floating-point drift occur
        prob_sum = float(np.sum(probs_vector))
        if prob_sum > 0:
            probs_vector = probs_vector / prob_sum

        probabilities: Dict[str, float] = {
            class_name: float(probs_vector[idx])
            for idx, class_name in enumerate(self.class_names)
        }

        best_idx = int(np.argmax(probs_vector))
        predicted_class = self.class_names[best_idx]
        confidence = float(probs_vector[best_idx])
        profile = TERRAIN_PROFILES.get(predicted_class, {})
        display_label = profile.get("display_name", predicted_class.title())

        return ClassificationResult(
            predicted_class=predicted_class,
            display_label=display_label,
            confidence=confidence,
            confidence_pct=round(confidence * 100.0, 2),
            probabilities=probabilities,
            inference_time_ms=round(elapsed_ms, 1),
        )
