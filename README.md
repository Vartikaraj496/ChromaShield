# ChromaShield AI — AI-Controlled Electrochromic Camouflage Textile

ChromaShield is an adaptive camouflage software prototype that captures terrain images, classifies the surrounding environment using **MobileNetV2 (TensorFlow/Keras)** into **Vegetation** or **Sand / Dry terrain**, applies stateful confidence-based decision logic, and sends high-level colour commands (`GREEN` or `SAND`) over USB Serial to an **ESP32** microcontroller.

The ESP32 interfaces with an external polarity-switching driver connected to a PANI-based electrochromic textile.

---

## Software Architecture

```text
Laptop Camera / Uploaded Image
        │
        ▼
[image_processing.py]  ──► Validate, resize to 224x224, scale [-1, 1]
        │
        ▼
[classifier.py]        ──► MobileNetV2 Transfer Learning ("vegetation" vs "sand")
        │
        ▼
[decision_logic.py]    ──► Confidence threshold + state-change deduplication
        │
        ▼
[esp32_controller.py]  ──► PySerial ("GREEN" / "SAND") OR Demo Mode Simulation
        │
        ▼
ESP32 + External Polarity Driver (Teammate Hardware) ──► PANI Textile
```

### Project Files

| File | Purpose |
| :--- | :--- |
| `app.py` | Streamlit engineering dashboard (camera, upload, prediction, textile preview, serial controls, Demo Mode) |
| `train_model.py` | MobileNetV2 transfer-learning training script (`dataset/vegetation/` & `dataset/sand/`) |
| `classifier.py` | Loads trained Keras model & metadata and runs terrain inference |
| `image_processing.py` | Image validation, OpenCV webcam capture, and MobileNetV2 preprocessing |
| `decision_logic.py` | Confidence filtering and state-change logic (`GREEN` / `SAND`) |
| `esp32_controller.py` | PySerial USB communication with automatic Demo Mode fallback |
| `config.py` | Central settings: file paths, thresholds, baud rate, and `COMMAND_MAP` |
| `test_chromashield.py` | Automated unit tests for preprocessing, decision logic, serial communication, and model loading |
| `assets/esp32_firmware_template.ino` | Starter Arduino/ESP32 sketch for your hardware teammate |

---

## Installation Steps (Windows)

> **Python Requirement:** TensorFlow on Windows requires **Python 3.10, 3.11, or 3.12**. (A pre-configured Python 3.12 virtual environment `.venv` may already exist in `ChromaShield_AI/`.)

Open **PowerShell** or **Command Prompt** inside the `ChromaShield_AI` folder:

```powershell
cd ChromaShield_AI
```

If creating a fresh virtual environment with Python 3.12:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `.venv` is already created, just activate it:

```powershell
.venv\Scripts\activate
```

---

## How to Run the Dashboard

From inside `ChromaShield_AI` with `.venv` activated:

```powershell
streamlit run app.py
```

Or double-click / run:

```powershell
.\run_dashboard.bat
```

Your browser will open the **CHROMASHIELD AI** dashboard automatically (usually at `http://localhost:8501`).

---

## How to Prepare the Dataset

Collect photos of the two terrain classes (`.jpg`, `.jpeg`, `.png`, `.bmp`, or `.webp`) and place them in:

```text
ChromaShield_AI/
└── dataset/
    ├── vegetation/   <-- Grass, leaves, trees, bushes, green foliage
    └── sand/         <-- Dry sand, desert soil, beige/tan dry ground
```

**Tips for a great college demo:**
- Aim for **50–100+ varied images per class** (different lighting, angles, distances). Minimum required by the script is 5 per class.
- Avoid blurry duplicates or mislabeled images.

---

## How to Train the MobileNetV2 Model

Once your dataset folders are populated, run:

```powershell
.venv\Scripts\activate
python train_model.py
```

Optional arguments:

```powershell
python train_model.py --epochs 15 --batch-size 16 --lr 0.001
```

What `train_model.py` does:
1. Validates all images in `dataset/vegetation/` and `dataset/sand/`.
2. Splits the dataset automatically (**80% training / 20% validation**).
3. Applies data augmentation (flips, rotation, zoom, contrast) + **MobileNetV2** transfer learning.
4. Saves the trained model to `models/chromashield_mobilenetv2.keras` and class metadata to `models/model_metadata.json`.

After training finishes, click **Reload Trained Model** in the dashboard sidebar (or restart Streamlit).

---

## How to Use Demo Mode (For Presentation Without Hardware)

Even before the ESP32 or PANI textile is connected:
1. Leave the ESP32 disconnected (or toggle **Force Demo Mode** in the sidebar).
2. **With a trained model:** Upload a photo or use your laptop webcam and click **Capture / Classify Terrain**. The dashboard displays real MobileNetV2 predictions, confidence, selected fabric colour, classification history, and **DEMO MODE** simulated serial commands.
3. **Without a trained model yet:** Use the **Demo Mode: Decision & Hardware Simulator** panel and the **Manual GREEN / SAND Test Buttons** to demonstrate the decision engine, state-change filtering, and simulated ESP32 output without faking AI predictions.

---

## How to Connect & Integrate the ESP32 Hardware

1. Flash `assets/esp32_firmware_template.ino` (or your teammate's firmware) onto the ESP32.
2. Plug the ESP32 into your Windows laptop via USB.
3. In the dashboard sidebar under **ESP32 USB Serial**:
   - Click **Refresh COM Ports**.
   - Select the ESP32 port (e.g., `COM3` or `COM4`) and baud rate (`115200`).
   - Click **Connect**.
4. Test with the **Send GREEN Command** and **Send SAND Command** buttons.
5. **Customizing Command Names:** If your teammate's ESP32 code expects different serial strings (e.g., `CMD_G` or `1`), open `config.py` and edit `COMMAND_MAP`:

```python
COMMAND_MAP = {
    "vegetation": "GREEN",
    "sand": "SAND",
}
```

> **Electrical Safety Note:** The laptop only sends high-level text commands (`GREEN\n` / `SAND\n`) over USB serial. Never drive electrochromic textile voltage/polarity directly from laptop ports or raw unbuffered GPIO pins—always use your teammate's external polarity driver circuit.

---

## Running Automated Tests

Verify image preprocessing, decision logic, mocked serial communication, and Keras model loading:

```powershell
.venv\Scripts\activate
python test_chromashield.py
```
