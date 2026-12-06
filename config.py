"""
Central configuration for ChromaShield AI.

Edit this file to customize paths, model parameters, confidence thresholds,
and ESP32 serial commands without touching the rest of the codebase.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
VEGETATION_DIR = DATASET_DIR / "vegetation"
SAND_DIR = DATASET_DIR / "sand"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

DEFAULT_MODEL_PATH = MODELS_DIR / "chromashield_mobilenetv2.keras"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

# ---------------------------------------------------------------------------
# Image & Model Configuration
# ---------------------------------------------------------------------------
IMAGE_SIZE = (224, 224)  # Standard MobileNetV2 input resolution
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Alphabetical order matches Keras image_dataset_from_directory default sorting.
# Class metadata will also be saved in model_metadata.json during training.
DEFAULT_CLASS_NAMES = ["sand", "vegetation"]

# Minimum recommended images per class for transfer learning
MIN_IMAGES_PER_CLASS = 10

# ---------------------------------------------------------------------------
# Terrain Display & Textile Appearance Mapping
# ---------------------------------------------------------------------------
TERRAIN_PROFILES = {
    "vegetation": {
        "display_name": "Vegetation / Green Terrain",
        "fabric_color_name": "Electrochromic Emerald Green",
        "color_hex": "#2E8B57",
        "accent_hex": "#34D399",
        "polarity_note": "Target PANI Oxidation State: Green",
    },
    "sand": {
        "display_name": "Sand / Dry Terrain",
        "fabric_color_name": "Electrochromic Sand Brown",
        "color_hex": "#C29B61",
        "accent_hex": "#D4A373",
        "polarity_note": "Target PANI Oxidation State: Sand / Yellow-Brown",
    },
}

UNCERTAIN_PROFILE = {
    "display_name": "Uncertain (Below Threshold)",
    "fabric_color_name": "Hold Previous State",
    "color_hex": "#4B5563",
    "accent_hex": "#9CA3AF",
    "polarity_note": "No polarity change requested",
}

# ---------------------------------------------------------------------------
# Decision-Making Logic Settings
# ---------------------------------------------------------------------------
DEFAULT_CONFIDENCE_THRESHOLD = 0.70  # 70% confidence required to trigger change

# ---------------------------------------------------------------------------
# ESP32 Serial Communication Settings
# ---------------------------------------------------------------------------
# IMPORTANT: Edit COMMAND_MAP if your hardware teammate uses different serial
# strings (for example "CMD_GREEN" or "1" / "2").
COMMAND_MAP = {
    "vegetation": "GREEN",
    "sand": "SAND",
}

DEFAULT_BAUD_RATE = 115200
BAUD_RATE_OPTIONS = [9600, 57600, 115200, 230400]
SERIAL_TIMEOUT_SECONDS = 1.0
COMMAND_LINE_ENDING = "\n"

# ---------------------------------------------------------------------------
# Wokwi Simulation Link (MQTT)
# ---------------------------------------------------------------------------
# When no USB ESP32 is connected, commands are published over MQTT so the
# Wokwi virtual ESP32 can receive them. Topic MUST match MQTT_TOPIC in the sketch.
MQTT_ENABLED = True
MQTT_BROKER = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_TOPIC = "chromashield/demo/control/a91f62c8"
MQTT_TIMEOUT_SECONDS = 5
