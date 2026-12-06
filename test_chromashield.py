"""
Automated verification test suite for ChromaShield AI.

Tests:
- Image validation and MobileNetV2 preprocessing (Module A)
- Safe camera fallback when camera index is unavailable (Module A)
- Missing-model safety & real TensorFlow MobileNetV2 round-trip inference (Module B)
- Decision-making logic, confidence threshold, and state-change filtering (Module C)
- Configurable command mapping & ESP32 Demo/Mocked Serial communication (Module D)

Run on Windows:
    python test_chromashield.py
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from classifier import TerrainClassifier
from decision_logic import CamouflageDecisionEngine
from esp32_controller import ESP32Controller
from image_processing import (
    capture_frame_from_camera,
    preprocess_for_mobilenet,
    validate_and_load_image,
)


class TestImageProcessing(unittest.TestCase):
    def test_preprocess_valid_image_shape_and_range(self) -> None:
        sample = np.full((300, 400, 3), 255, dtype=np.uint8)
        model_input, preview_rgb = preprocess_for_mobilenet(sample, target_size=(224, 224))

        self.assertEqual(model_input.shape, (1, 224, 224, 3))
        self.assertEqual(model_input.dtype, np.float32)
        self.assertEqual(preview_rgb.shape, (224, 224, 3))
        self.assertAlmostEqual(float(model_input.max()), 1.0, places=4)

        black = np.zeros((100, 100, 3), dtype=np.uint8)
        black_input, _ = preprocess_for_mobilenet(black)
        self.assertAlmostEqual(float(black_input.min()), -1.0, places=4)

    def test_invalid_image_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            validate_and_load_image(b"not-an-image-file")

        with self.assertRaises(ValueError):
            validate_and_load_image(np.zeros((0, 0, 3), dtype=np.uint8))

    def test_unavailable_camera_fails_gracefully(self) -> None:
        ok, frame, msg = capture_frame_from_camera(camera_index=99)
        self.assertFalse(ok)
        self.assertIsNone(frame)
        self.assertTrue(len(msg) > 0)


class TestDecisionLogic(unittest.TestCase):
    def test_state_change_and_threshold_filtering(self) -> None:
        engine = CamouflageDecisionEngine(confidence_threshold=0.75)

        # 1. Vegetation above threshold -> sends GREEN
        d1 = engine.evaluate("vegetation", 0.90)
        self.assertTrue(d1.meets_threshold)
        self.assertEqual(d1.command, "GREEN")
        self.assertTrue(d1.state_changed)
        self.assertTrue(d1.should_send_command)

        # 2. Same state again -> suppresses duplicate command
        d2 = engine.evaluate("vegetation", 0.85)
        self.assertTrue(d2.meets_threshold)
        self.assertEqual(d2.command, "GREEN")
        self.assertFalse(d2.state_changed)
        self.assertFalse(d2.should_send_command)

        # 3. Low-confidence Sand -> holds VEGETATION state
        d3 = engine.evaluate("sand", 0.60)
        self.assertFalse(d3.meets_threshold)
        self.assertIsNone(d3.command)
        self.assertFalse(d3.should_send_command)
        self.assertEqual(engine.current_state, "vegetation")

        # 4. High-confidence Sand -> state changes & sends SAND
        d4 = engine.evaluate("sand", 0.82)
        self.assertTrue(d4.meets_threshold)
        self.assertEqual(d4.command, "SAND")
        self.assertTrue(d4.state_changed)
        self.assertTrue(d4.should_send_command)

    def test_custom_command_mapping(self) -> None:
        engine = CamouflageDecisionEngine(
            confidence_threshold=0.70,
            command_map={"vegetation": "CMD_VEG", "sand": "CMD_DRY"},
        )
        res = engine.evaluate("sand", 0.91)
        self.assertEqual(res.command, "CMD_DRY")
        self.assertTrue(res.should_send_command)


class TestESP32Controller(unittest.TestCase):
    def test_demo_mode_when_disconnected(self) -> None:
        ctrl = ESP32Controller(use_mqtt=False)
        self.assertFalse(ctrl.is_connected)

        res = ctrl.send_command("GREEN", simulate_if_disconnected=True)
        self.assertTrue(res.success)
        self.assertTrue(res.simulated)
        self.assertEqual(res.mode, "DEMO MODE")
        self.assertEqual(res.command, "GREEN")
        self.assertIn("NOT changed", res.message)

    def test_mocked_hardware_serial_write(self) -> None:
        ctrl = ESP32Controller(use_mqtt=False)
        mock_serial = MagicMock()
        mock_serial.is_open = True
        mock_serial.in_waiting = 1
        mock_serial.readline.return_value = b"ACK:SAND\n"

        ctrl._serial_conn = mock_serial
        ctrl.port = "COM99"
        ctrl.baud_rate = 115200

        res = ctrl.send_command("SAND")
        self.assertTrue(res.success)
        self.assertFalse(res.simulated)
        self.assertEqual(res.mode, "HARDWARE")
        self.assertEqual(res.response, "ACK:SAND")
        mock_serial.write.assert_called_once_with(b"SAND\n")
        mock_serial.flush.assert_called_once()


class TestClassifier(unittest.TestCase):
    def test_missing_model_does_not_fake_predictions(self) -> None:
        clf = TerrainClassifier(
            model_path=Path("models/does_not_exist.keras"),
            metadata_path=Path("models/does_not_exist.json"),
        )
        ok, msg = clf.load_model()
        self.assertFalse(ok)
        self.assertFalse(clf.is_loaded)
        self.assertIn("not found", msg.lower())

        dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
        with self.assertRaises(RuntimeError):
            clf.predict(dummy_img)

    def test_keras_model_save_load_and_predict(self) -> None:
        """Verify real TensorFlow/Keras model loading and inference end-to-end."""
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "test_model.keras"
            meta_path = tmp / "test_meta.json"

            # Lightweight Keras model matching MobileNetV2 input/output signature
            inputs = tf.keras.Input(shape=(224, 224, 3))
            x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
            outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
            model = tf.keras.Model(inputs, outputs)
            model.save(model_path)

            meta_path.write_text(
                json.dumps({"class_names": ["sand", "vegetation"], "image_size": [224, 224]}),
                encoding="utf-8",
            )

            clf = TerrainClassifier(model_path=model_path, metadata_path=meta_path)
            loaded, msg = clf.load_model()
            self.assertTrue(loaded, msg)

            img_path = tmp / "sample.png"
            Image.new("RGB", (256, 256), color=(34, 139, 34)).save(img_path)
            loaded_rgb = validate_and_load_image(img_path)

            result = clf.predict(loaded_rgb)
            self.assertIn(result.predicted_class, ("sand", "vegetation"))
            self.assertGreaterEqual(result.confidence, 0.0)
            self.assertLessEqual(result.confidence, 1.0)
            self.assertAlmostEqual(sum(result.probabilities.values()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
