"""
ChromaShield AI - Streamlit Engineering Dashboard (Modules A, B, C, D, E, F).

Run on Windows:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from classifier import TerrainClassifier
from config import (
    BAUD_RATE_OPTIONS,
    COMMAND_MAP,
    DEFAULT_BAUD_RATE,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_PATH,
    IMAGE_SIZE,
    SAND_DIR,
    TERRAIN_PROFILES,
    VEGETATION_DIR,
)
from decision_logic import CamouflageDecisionEngine
from esp32_controller import ESP32Controller
from image_processing import (
    capture_frame_from_camera,
    compute_image_diagnostics,
    preprocess_for_mobilenet,
    validate_and_load_image,
)

# ---------------------------------------------------------------------------
# Page Setup & Dark Engineering Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ChromaShield AI | Adaptive Camouflage Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply dark engineering dashboard theme with green and sand-brown accents."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0b1116;
            color: #e5e7eb;
        }
        [data-testid="stSidebar"] {
            background-color: #111921;
            border-right: 1px solid #243240;
        }
        .cs-header {
            background: linear-gradient(135deg, #111b22 0%, #15241e 55%, #231d14 100%);
            border: 1px solid #2a3b47;
            border-left: 5px solid #2e8b57;
            border-right: 5px solid #c29b61;
            border-radius: 10px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1rem;
        }
        .cs-title {
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #f3f4f6;
            margin: 0;
        }
        .cs-subtitle {
            font-size: 0.98rem;
            color: #c29b61;
            margin: 0.25rem 0 0 0;
            font-weight: 500;
        }
        .cs-badge-demo {
            display: inline-block;
            background-color: rgba(194, 155, 97, 0.16);
            color: #e6c288;
            border: 1px solid #c29b61;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .cs-badge-hw {
            display: inline-block;
            background-color: rgba(46, 139, 87, 0.20);
            color: #5eead4;
            border: 1px solid #2e8b57;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .cs-panel {
            background-color: #121a22;
            border: 1px solid #243240;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }
        .cs-swatch {
            border-radius: 10px;
            padding: 1.1rem;
            border: 2px solid rgba(255, 255, 255, 0.18);
            background-image: repeating-linear-gradient(
                45deg,
                rgba(255, 255, 255, 0.04),
                rgba(255, 255, 255, 0.04) 8px,
                rgba(0, 0, 0, 0.05) 8px,
                rgba(0, 0, 0, 0.05) 16px
            );
            text-align: center;
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
        }
        .cs-metric-card {
            background-color: #121a22;
            border: 1px solid #243240;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            height: 100%;
        }
        .cs-metric-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #9ca3af;
            margin-bottom: 0.2rem;
        }
        .cs-metric-value {
            font-size: 1.1rem;
            font-weight: 700;
            color: #f3f4f6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    if "classifier" not in st.session_state:
        clf = TerrainClassifier()
        clf.load_model()
        st.session_state.classifier = clf

    if "decision_engine" not in st.session_state:
        st.session_state.decision_engine = CamouflageDecisionEngine(
            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD
        )

    if "esp32" not in st.session_state:
        st.session_state.esp32 = ESP32Controller()

    if "current_image_rgb" not in st.session_state:
        st.session_state.current_image_rgb = None
    if "current_image_source" not in st.session_state:
        st.session_state.current_image_source = "None"
    if "last_classification" not in st.session_state:
        st.session_state.last_classification = None
    if "last_decision" not in st.session_state:
        st.session_state.last_decision = None
    if "last_serial_result" not in st.session_state:
        st.session_state.last_serial_result = None
    if "classification_history" not in st.session_state:
        st.session_state.classification_history = []
    if "force_demo_mode" not in st.session_state:
        st.session_state.force_demo_mode = False
    if "available_ports" not in st.session_state:
        st.session_state.available_ports = ESP32Controller.list_available_ports()
    if "serial_feedback" not in st.session_state:
        st.session_state.serial_feedback = None
    if "camera_error" not in st.session_state:
        st.session_state.camera_error = None


# ---------------------------------------------------------------------------
# Helper Actions
# ---------------------------------------------------------------------------
def record_history_entry(
    source: str,
    terrain_label: str,
    confidence_pct: Optional[float],
    command: Optional[str],
    state_changed: bool,
    mode_label: str,
    note: str,
) -> None:
    st.session_state.classification_history.insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Source": source,
            "Predicted Terrain": terrain_label,
            "Confidence": f"{confidence_pct:.1f}%" if confidence_pct is not None else "Manual",
            "Command": command or "HOLD",
            "Tx Status": "Sent" if state_changed else "Held / No Change",
            "Mode": mode_label,
            "Details": note,
        },
    )


def execute_command_transmission(command: str, source_label: str) -> None:
    esp32: ESP32Controller = st.session_state.esp32
    force_demo = bool(st.session_state.force_demo_mode)
    tx_result = esp32.send_command(
        command=command,
        simulate_if_disconnected=True,
        force_demo_mode=force_demo,
    )
    st.session_state.last_serial_result = tx_result
    st.session_state.serial_feedback = (
        "success" if tx_result.success else "error",
        tx_result.message,
    )
    if source_label == "Manual Test":
        engine: CamouflageDecisionEngine = st.session_state.decision_engine
        terrain_key = engine.set_manual_state(command)
        profile = TERRAIN_PROFILES.get(terrain_key, {})
        record_history_entry(
            source="Manual Test Button",
            terrain_label=profile.get("display_name", command),
            confidence_pct=None,
            command=command,
            state_changed=True,
            mode_label=tx_result.mode,
            note=tx_result.message,
        )


def run_ai_classification_pipeline(image_rgb: np.ndarray, source_label: str) -> None:
    clf: TerrainClassifier = st.session_state.classifier
    engine: CamouflageDecisionEngine = st.session_state.decision_engine
    esp32: ESP32Controller = st.session_state.esp32
    force_demo = bool(st.session_state.force_demo_mode)

    result = clf.predict(image_rgb)
    decision = engine.evaluate(result.predicted_class, result.confidence)

    st.session_state.last_classification = {
        "predicted_class": result.predicted_class,
        "display_label": result.display_label,
        "confidence": result.confidence,
        "confidence_pct": result.confidence_pct,
        "probabilities": result.probabilities,
        "inference_time_ms": result.inference_time_ms,
        "is_simulated_scenario": False,
    }
    st.session_state.last_decision = decision

    mode_label = "DEMO MODE" if (force_demo or not esp32.is_connected) else "HARDWARE"
    tx_note = decision.reason

    if decision.should_send_command and decision.command:
        tx_result = esp32.send_command(
            command=decision.command,
            simulate_if_disconnected=True,
            force_demo_mode=force_demo,
        )
        st.session_state.last_serial_result = tx_result
        mode_label = tx_result.mode
        tx_note = f"{decision.reason} | {tx_result.message}"

    record_history_entry(
        source=source_label,
        terrain_label=result.display_label,
        confidence_pct=result.confidence_pct,
        command=decision.command if decision.should_send_command else None,
        state_changed=decision.should_send_command,
        mode_label=mode_label,
        note=tx_note,
    )


def run_demo_scenario_pipeline(terrain_key: str, simulated_confidence: float) -> None:
    """
    Demo Mode helper when no trained model is available yet.
    Explicitly labeled as a manual scenario simulation (NOT an AI prediction).
    """
    engine: CamouflageDecisionEngine = st.session_state.decision_engine
    esp32: ESP32Controller = st.session_state.esp32
    force_demo = bool(st.session_state.force_demo_mode)

    profile = TERRAIN_PROFILES[terrain_key]
    decision = engine.evaluate(terrain_key, simulated_confidence)

    st.session_state.last_classification = {
        "predicted_class": terrain_key,
        "display_label": f"{profile['display_name']} (Scenario Simulation)",
        "confidence": simulated_confidence,
        "confidence_pct": round(simulated_confidence * 100.0, 1),
        "probabilities": {
            terrain_key: simulated_confidence,
            ("sand" if terrain_key == "vegetation" else "vegetation"): round(1.0 - simulated_confidence, 4),
        },
        "inference_time_ms": 0.0,
        "is_simulated_scenario": True,
    }
    st.session_state.last_decision = decision

    mode_label = "DEMO MODE" if (force_demo or not esp32.is_connected) else "HARDWARE"
    tx_note = decision.reason
    if decision.should_send_command and decision.command:
        tx_result = esp32.send_command(
            command=decision.command,
            simulate_if_disconnected=True,
            force_demo_mode=force_demo,
        )
        st.session_state.last_serial_result = tx_result
        mode_label = tx_result.mode
        tx_note = f"{decision.reason} | {tx_result.message}"

    record_history_entry(
        source="Demo Scenario Trigger",
        terrain_label=f"{profile['display_name']} (Simulated)",
        confidence_pct=round(simulated_confidence * 100.0, 1),
        command=decision.command if decision.should_send_command else None,
        state_changed=decision.should_send_command,
        mode_label=mode_label,
        note=tx_note,
    )


# ---------------------------------------------------------------------------
# Sidebar: Configuration & ESP32 Serial Panel
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    clf: TerrainClassifier = st.session_state.classifier
    engine: CamouflageDecisionEngine = st.session_state.decision_engine
    esp32: ESP32Controller = st.session_state.esp32

    with st.sidebar:
        st.markdown("### System Controls")

        # Operating mode toggle
        st.session_state.force_demo_mode = st.toggle(
            "Force Demo Mode (Simulate Hardware)",
            value=st.session_state.force_demo_mode,
            help="When enabled, commands are simulated even if an ESP32 is connected.",
        )

        # AI Model Status
        st.markdown("#### AI Model (MobileNetV2)")
        if clf.is_loaded:
            st.success(clf.status_message)
        else:
            st.warning("Trained model not found. Demo / simulation tools remain active.")

        if st.button("Reload Trained Model", use_container_width=True):
            _, msg = clf.load_model()
            if clf.is_loaded:
                st.success(msg)
            else:
                st.warning(msg)

        st.divider()

        # Decision Engine Settings
        st.markdown("#### Decision Logic Settings")
        threshold_pct = st.slider(
            "Confidence Threshold (%)",
            min_value=50,
            max_value=99,
            value=int(round(engine.confidence_threshold * 100)),
            step=1,
            help="Predictions below this confidence will hold the previous textile state.",
        )
        engine.set_threshold(threshold_pct / 100.0)

        st.caption(
            f"Command Mapping: `vegetation → {COMMAND_MAP['vegetation']}` | "
            f"`sand → {COMMAND_MAP['sand']}`"
        )

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if st.button("Reset State", use_container_width=True):
                engine.reset()
                st.session_state.last_decision = None
                st.toast("Decision state reset to STANDBY.")
        with col_r2:
            if st.button("Clear History", use_container_width=True):
                st.session_state.classification_history = []
                esp32.command_history = []
                st.toast("History cleared.")

        st.divider()

        # ESP32 Serial Settings
        st.markdown("#### ESP32 USB Serial")
        if st.button("Refresh COM Ports", use_container_width=True):
            st.session_state.available_ports = ESP32Controller.list_available_ports()

        detected_ports = st.session_state.available_ports
        port_options = [p["port"] for p in detected_ports]
        port_labels = {p["port"]: f"{p['port']} — {p['description']}" for p in detected_ports}

        if port_options:
            selected_port = st.selectbox(
                "COM Port",
                options=port_options,
                format_func=lambda p: port_labels.get(p, p),
            )
        else:
            selected_port = st.text_input(
                "COM Port (No USB serial detected)",
                value="COM3",
                help="Connect ESP32 via USB and click Refresh COM Ports.",
            )

        baud_rate = st.selectbox(
            "Baud Rate",
            options=BAUD_RATE_OPTIONS,
            index=BAUD_RATE_OPTIONS.index(DEFAULT_BAUD_RATE),
        )

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            if st.button("Connect", type="primary", use_container_width=True):
                ok, msg = esp32.connect(selected_port, baud_rate)
                st.session_state.serial_feedback = ("success" if ok else "error", msg)
        with btn_c2:
            if st.button("Disconnect", use_container_width=True):
                ok, msg = esp32.disconnect()
                st.session_state.serial_feedback = ("info" if ok else "error", msg)

        if esp32.is_connected:
            st.success(f"Connected: {esp32.port} @ {esp32.baud_rate} baud")
        else:
            st.info("ESP32 Disconnected — Running in DEMO MODE Simulation")

        if st.session_state.serial_feedback:
            level, text = st.session_state.serial_feedback
            if level == "error":
                st.error(text)
            elif level == "success":
                st.success(text)
            else:
                st.info(text)


# ---------------------------------------------------------------------------
# Main Dashboard Rendering
# ---------------------------------------------------------------------------
def render_header_and_kpis() -> None:
    clf: TerrainClassifier = st.session_state.classifier
    engine: CamouflageDecisionEngine = st.session_state.decision_engine
    esp32: ESP32Controller = st.session_state.esp32
    force_demo = bool(st.session_state.force_demo_mode)

    is_hardware_active = esp32.is_connected and not force_demo
    mode_badge = (
        '<span class="cs-badge-hw">HARDWARE MODE — ESP32 LINKED</span>'
        if is_hardware_active
        else '<span class="cs-badge-demo">DEMO MODE — SIMULATED HARDWARE</span>'
    )

    st.markdown(
        f"""
        <div class="cs-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <p class="cs-title">CHROMASHIELD AI</p>
                    <p class="cs-subtitle">AI-Controlled Electrochromic Camouflage Textile</p>
                </div>
                <div>{mode_badge}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    last_cls = st.session_state.last_classification
    active_state = engine.current_state
    active_profile = TERRAIN_PROFILES.get(active_state) if active_state else None

    terrain_text = last_cls["display_label"] if last_cls else "Awaiting Image"
    confidence_text = (
        f"{last_cls['confidence_pct']:.1f}%"
        if last_cls is not None
        else ("Model Missing" if not clf.is_loaded else "—")
    )
    fabric_text = active_profile["fabric_color_name"] if active_profile else "Standby (Neutral)"
    wokwi_active = esp32.last_mode == "WOKWI (MQTT)" and not force_demo
    esp_text = (
        f"Connected ({esp32.port})"
        if esp32.is_connected
        else ("Wokwi via MQTT" if wokwi_active else "Disconnected (Simulated)")
    )
    mode_text = (
        "Hardware Mode" if is_hardware_active
        else ("Wokwi Simulation" if wokwi_active else "Demo Mode")
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    cards = [
        (k1, "Predicted Terrain", terrain_text),
        (k2, "AI Confidence", confidence_text),
        (k3, "Selected Fabric Colour", fabric_text),
        (k4, "ESP32 Connection", esp_text),
        (k5, "Operating Mode", mode_text),
    ]
    for col, label, value in cards:
        with col:
            st.markdown(
                f"""
                <div class="cs-metric-card">
                    <div class="cs-metric-label">{label}</div>
                    <div class="cs-metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_camera_and_input_column() -> None:
    st.subheader("1. Camera & Image Input")

    input_method = st.radio(
        "Select Input Source",
        options=["Upload Terrain Image", "Browser Camera (Webcam)", "OpenCV Laptop Camera"],
        horizontal=True,
    )

    if input_method == "Upload Terrain Image":
        uploaded = st.file_uploader(
            "Upload a terrain photo (JPG, PNG, BMP, WEBP)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )
        if uploaded is not None:
            try:
                img_rgb = validate_and_load_image(uploaded)
                st.session_state.current_image_rgb = img_rgb
                st.session_state.current_image_source = f"Upload: {uploaded.name}"
                st.session_state.camera_error = None
            except ValueError as exc:
                st.error(f"Invalid image: {exc}")

    elif input_method == "Browser Camera (Webcam)":
        cam_photo = st.camera_input("Capture terrain using laptop webcam")
        if cam_photo is not None:
            try:
                img_rgb = validate_and_load_image(cam_photo)
                st.session_state.current_image_rgb = img_rgb
                st.session_state.current_image_source = "Webcam (Browser)"
                st.session_state.camera_error = None
            except ValueError as exc:
                st.error(f"Camera image error: {exc}")

    else:
        cam_idx = st.number_input("OpenCV Camera Index", min_value=0, max_value=5, value=0, step=1)
        if st.button("Capture Frame from OpenCV Camera", use_container_width=True):
            ok, frame_rgb, msg = capture_frame_from_camera(camera_index=int(cam_idx))
            if ok and frame_rgb is not None:
                st.session_state.current_image_rgb = frame_rgb
                st.session_state.current_image_source = f"OpenCV Camera #{int(cam_idx)}"
                st.session_state.camera_error = None
                st.success(msg)
            else:
                st.session_state.camera_error = msg

        if st.session_state.camera_error:
            st.warning(st.session_state.camera_error)

    # Display active image + preprocessed 224x224 preview
    current_img = st.session_state.current_image_rgb
    if current_img is not None:
        _, preview_rgb = preprocess_for_mobilenet(current_img, target_size=IMAGE_SIZE)
        diag = compute_image_diagnostics(current_img)

        img_c1, img_c2 = st.columns([2, 1])
        with img_c1:
            st.image(
                current_img,
                caption=f"Input Image ({st.session_state.current_image_source}) — {diag['width']}x{diag['height']}",
                use_container_width=True,
            )
        with img_c2:
            st.image(
                preview_rgb,
                caption=f"Preprocessed ({IMAGE_SIZE[0]}x{IMAGE_SIZE[1]})",
                use_container_width=True,
            )
            st.caption(
                f"Mean RGB: R={diag['mean_r']}, G={diag['mean_g']}, B={diag['mean_b']}"
            )

        clf: TerrainClassifier = st.session_state.classifier
        if clf.is_loaded:
            if st.button("Capture / Classify Terrain", type="primary", use_container_width=True):
                try:
                    run_ai_classification_pipeline(
                        current_img,
                        st.session_state.current_image_source,
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Classification error: {exc}")
        else:
            st.button(
                "Classify Terrain (Requires Trained Model)",
                disabled=True,
                use_container_width=True,
            )
    else:
        st.info(
            "No image loaded yet. Upload a terrain image or capture one with your laptop camera."
        )


def render_classification_and_textile_column() -> None:
    st.subheader("2. AI Prediction, Decision & Textile Control")

    clf: TerrainClassifier = st.session_state.classifier
    engine: CamouflageDecisionEngine = st.session_state.decision_engine
    esp32: ESP32Controller = st.session_state.esp32
    force_demo = bool(st.session_state.force_demo_mode)
    is_hardware_active = esp32.is_connected and not force_demo

    # Missing Model Setup Instructions + Honest Demo Simulator
    if not clf.is_loaded:
        st.warning(
            f"**Trained MobileNetV2 Model Not Found** (`{DEFAULT_MODEL_PATH.name}`)\n\n"
            "ChromaShield does not generate fake AI predictions. To enable real image classification:\n"
            f"1. Add vegetation photos to `{VEGETATION_DIR}`\n"
            f"2. Add sand / dry terrain photos to `{SAND_DIR}`\n"
            "3. Run `python train_model.py` in your terminal, then click **Reload Trained Model** in the sidebar."
        )

        with st.expander("Demo Mode: Decision & Hardware Simulator (No Trained Model Required)", expanded=True):
            st.caption(
                "Use these explicit scenario buttons during your presentation to demonstrate "
                "Decision Logic, State-Change Filtering, Textile Colour Selection, and ESP32/Demo Commands "
                "without faking an AI prediction."
            )
            sim_conf = st.slider(
                "Simulated Scenario Confidence (%)",
                min_value=50,
                max_value=99,
                value=88,
                step=1,
            )
            s1, s2 = st.columns(2)
            with s1:
                if st.button("Simulate Vegetation Scenario", use_container_width=True):
                    run_demo_scenario_pipeline("vegetation", sim_conf / 100.0)
                    st.rerun()
            with s2:
                if st.button("Simulate Sand Scenario", use_container_width=True):
                    run_demo_scenario_pipeline("sand", sim_conf / 100.0)
                    st.rerun()

    # Show latest classification & decision details
    last_cls = st.session_state.last_classification
    last_dec = st.session_state.last_decision

    if last_cls is not None and last_dec is not None:
        st.markdown("#### Classification Result")
        st.write(f"**Predicted Terrain:** {last_cls['display_label']}")
        st.progress(min(max(float(last_cls["confidence"]), 0.0), 1.0))

        p_veg = last_cls["probabilities"].get("vegetation", 0.0) * 100.0
        p_sand = last_cls["probabilities"].get("sand", 0.0) * 100.0
        c_a, c_b = st.columns(2)
        c_a.metric("Vegetation Probability", f"{p_veg:.1f}%")
        c_b.metric("Sand Probability", f"{p_sand:.1f}%")

        if last_dec.meets_threshold:
            st.success(last_dec.reason)
        else:
            st.warning(last_dec.reason)

    # Electrochromic Textile Visual Preview
    active_state = engine.current_state
    active_profile = TERRAIN_PROFILES.get(active_state) if active_state else None
    swatch_hex = active_profile["color_hex"] if active_profile else "#1f2937"
    swatch_title = (
        active_profile["fabric_color_name"] if active_profile else "STANDBY — NO ACTIVE STATE"
    )
    swatch_cmd = COMMAND_MAP[active_state] if active_state in COMMAND_MAP else "NONE"
    hardware_notice = (
        f"HARDWARE MODE: Command '{swatch_cmd}' sent to ESP32 ({esp32.port})."
        if is_hardware_active
        else "DEMO MODE: Simulated textile preview only — physical textile NOT connected."
    )

    st.markdown(
        f"""
        <div class="cs-swatch" style="background-color: {swatch_hex};">
            <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.08em; color:#f9fafb; opacity:0.9;">
                Target Electrochromic PANI Textile State
            </div>
            <div style="font-size:1.35rem; font-weight:800; color:#ffffff; margin-top:0.25rem;">
                {swatch_title}
            </div>
            <div style="font-size:0.85rem; color:#f3f4f6; margin-top:0.35rem;">
                Active Command: <strong>{swatch_cmd}</strong> &nbsp;|&nbsp; {hardware_notice}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Latest Serial / Simulated Command Status
    last_tx = st.session_state.last_serial_result
    if last_tx is not None:
        if last_tx.simulated:
            st.info(f"[{last_tx.timestamp}] {last_tx.message}")
        elif last_tx.success:
            st.success(f"[{last_tx.timestamp}] {last_tx.message} (Resp: {last_tx.response})")
        else:
            st.error(f"[{last_tx.timestamp}] {last_tx.message}")

    # Manual GREEN / SAND Test Buttons
    st.markdown("#### Manual ESP32 / Demo Test Controls")
    st.caption(
        "Send a test command directly over USB serial (or simulate it in Demo Mode). "
        "Electrical polarity switching is handled safely by the ESP32 and external driver."
    )
    m1, m2 = st.columns(2)
    with m1:
        if st.button(f"Send {COMMAND_MAP['vegetation']} Command", use_container_width=True):
            execute_command_transmission(COMMAND_MAP["vegetation"], "Manual Test")
            st.rerun()
    with m2:
        if st.button(f"Send {COMMAND_MAP['sand']} Command", use_container_width=True):
            execute_command_transmission(COMMAND_MAP["sand"], "Manual Test")
            st.rerun()


def render_history_and_docs() -> None:
    st.divider()
    tab_hist, tab_serial, tab_arch = st.tabs(
        ["Classification History", "ESP32 Command Log", "System Architecture & Setup"]
    )

    with tab_hist:
        history = st.session_state.classification_history
        if history:
            st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
        else:
            st.info("No classifications or test events recorded yet in this session.")

    with tab_serial:
        esp32: ESP32Controller = st.session_state.esp32
        if esp32.command_history:
            rows = [
                {
                    "Time": item.timestamp,
                    "Mode": item.mode,
                    "Command": item.command,
                    "Port": item.port or "Simulated",
                    "Success": "Yes" if item.success else "No",
                    "Response / Status": item.response,
                    "Details": item.message,
                }
                for item in reversed(esp32.command_history)
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No ESP32 commands transmitted or simulated yet.")

    with tab_arch:
        st.markdown(
            """
            **ChromaShield Signal & Hardware Pipeline**
            1. **Camera / Image Input (`image_processing.py`)**: Captures laptop webcam frame or uploaded image and preprocesses to `224x224` RGB (`[-1, 1]`).
            2. **AI Terrain Classification (`classifier.py`)**: MobileNetV2 transfer-learning model predicts `Vegetation` or `Sand` with a confidence score.
            3. **Decision Engine (`decision_logic.py`)**: Checks the confidence threshold and ensures a new command is issued **only when the terrain state changes**.
            4. **Serial Communication (`esp32_controller.py`)**: Sends `GREEN` or `SAND` over USB serial via PySerial (or runs cleanly in **DEMO MODE** without hardware).
            5. **External Hardware (Teammate Module)**: ESP32 receives the text command and drives an external polarity-switching circuit connected to the PANI electrochromic textile.
            """
        )


def main() -> None:
    inject_custom_css()
    init_session_state()
    render_sidebar()
    render_header_and_kpis()

    left_col, right_col = st.columns([1, 1], gap="large")
    with left_col:
        render_camera_and_input_column()
    with right_col:
        render_classification_and_textile_column()

    render_history_and_docs()


if __name__ == "__main__":
    main()
