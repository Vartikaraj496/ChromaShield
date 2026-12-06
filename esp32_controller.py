"""
Module D: ESP32 Serial Communication Controller.

Communicates with an ESP32 over USB serial using PySerial.
Safety rule: This module NEVER controls voltage or polarity directly;
it only sends high-level text commands (e.g., GREEN, SAND) so the ESP32
and external polarity driver handle hardware switching safely.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from config import (
    COMMAND_LINE_ENDING,
    COMMAND_MAP,
    DEFAULT_BAUD_RATE,
    MQTT_BROKER,
    MQTT_ENABLED,
    MQTT_PORT,
    MQTT_TIMEOUT_SECONDS,
    MQTT_TOPIC,
    SERIAL_TIMEOUT_SECONDS,
)

try:
    import paho.mqtt.client as mqtt_client
    PAHO_AVAILABLE = True
except ImportError:
    mqtt_client = None  # type: ignore[assignment]
    PAHO_AVAILABLE = False

try:
    import serial
    import serial.tools.list_ports
    PYSERIAL_AVAILABLE = True
except ImportError:
    serial = None  # type: ignore[assignment]
    PYSERIAL_AVAILABLE = False


@dataclass
class SerialActionResult:
    """Result of sending a command or managing a serial connection."""

    success: bool
    simulated: bool
    mode: str  # "HARDWARE" or "DEMO MODE"
    command: str
    port: Optional[str]
    baud_rate: Optional[int]
    response: str
    message: str
    timestamp: str


class ESP32Controller:
    """Manages USB serial communication with the ESP32, with Demo Mode fallback."""

    def __init__(
        self,
        command_map: Optional[Dict[str, str]] = None,
        use_mqtt: bool = MQTT_ENABLED,
    ) -> None:
        self.command_map: Dict[str, str] = dict(command_map or COMMAND_MAP)
        self.use_mqtt: bool = use_mqtt
        self._serial_conn = None
        self.port: Optional[str] = None
        self.baud_rate: int = DEFAULT_BAUD_RATE
        self.last_error: Optional[str] = None
        self.last_command: Optional[str] = None
        self.last_mode: str = "DEMO MODE"
        self.command_history: List[SerialActionResult] = []

    @property
    def is_connected(self) -> bool:
        return bool(self._serial_conn is not None and getattr(self._serial_conn, "is_open", False))

    @staticmethod
    def list_available_ports() -> List[Dict[str, str]]:
        """Return detected serial COM ports on the system."""
        if not PYSERIAL_AVAILABLE:
            return []
        ports = []
        for info in serial.tools.list_ports.comports():
            ports.append(
                {
                    "port": info.device,
                    "description": info.description or "Serial Device",
                }
            )
        return ports

    def connect(self, port: str, baud_rate: int = DEFAULT_BAUD_RATE) -> Tuple[bool, str]:
        """Open a PySerial connection to the specified COM port."""
        if not PYSERIAL_AVAILABLE:
            self.last_error = "PySerial is not installed. Run: pip install pyserial"
            return False, self.last_error

        clean_port = (port or "").strip()
        if not clean_port:
            self.last_error = "Please select or enter a valid COM port (e.g., COM3)."
            return False, self.last_error

        self.disconnect()

        try:
            self._serial_conn = serial.Serial(
                port=clean_port,
                baudrate=int(baud_rate),
                timeout=SERIAL_TIMEOUT_SECONDS,
                write_timeout=SERIAL_TIMEOUT_SECONDS,
            )
            self.port = clean_port
            self.baud_rate = int(baud_rate)
            self.last_error = None
            return True, f"Connected to ESP32 on {clean_port} at {baud_rate} baud."
        except Exception as exc:
            self._serial_conn = None
            self.port = None
            self.last_error = f"Serial connection failed on {clean_port}: {exc}"
            return False, self.last_error

    def disconnect(self) -> Tuple[bool, str]:
        """Close the active serial connection if open."""
        if self._serial_conn is not None:
            try:
                if getattr(self._serial_conn, "is_open", False):
                    self._serial_conn.close()
            except Exception as exc:
                self._serial_conn = None
                self.port = None
                self.last_error = f"Error closing serial port: {exc}"
                return False, self.last_error

        old_port = self.port
        self._serial_conn = None
        self.port = None
        self.last_error = None
        msg = f"Disconnected from {old_port}." if old_port else "Serial port disconnected."
        return True, msg

    def send_command(
        self,
        command: str,
        simulate_if_disconnected: bool = True,
        force_demo_mode: bool = False,
    ) -> SerialActionResult:
        """
        Send a high-level command (e.g. GREEN or SAND) to the ESP32.
        Falls back cleanly to DEMO MODE simulation when hardware is disconnected.
        """
        clean_cmd = (command or "").strip().upper()
        timestamp = datetime.now().strftime("%H:%M:%S")

        if not clean_cmd:
            raise ValueError("Command cannot be empty.")

        # Wokwi simulation link: publish over MQTT when no USB ESP32 is connected
        if self.use_mqtt and not force_demo_mode and not self.is_connected:
            mqtt_result = self._send_via_mqtt(clean_cmd, timestamp)
            if mqtt_result.success:
                return mqtt_result

        if force_demo_mode or not self.is_connected:
            if not simulate_if_disconnected and not force_demo_mode:
                result = SerialActionResult(
                    success=False,
                    simulated=False,
                    mode="HARDWARE",
                    command=clean_cmd,
                    port=self.port,
                    baud_rate=self.baud_rate,
                    response="",
                    message="ESP32 is not connected. Hardware command was not sent.",
                    timestamp=timestamp,
                )
                self.command_history.append(result)
                return result

            reason_prefix = "DEMO MODE (Forced)" if force_demo_mode else "DEMO MODE (No ESP32 Connected)"
            result = SerialActionResult(
                success=True,
                simulated=True,
                mode="DEMO MODE",
                command=clean_cmd,
                port=None,
                baud_rate=None,
                response=f"SIMULATED_ACK:{clean_cmd}",
                message=(
                    f"{reason_prefix}: Simulated command '{clean_cmd}'. "
                    "Physical PANI textile was NOT changed."
                ),
                timestamp=timestamp,
            )
            self.last_command = clean_cmd
            self.last_mode = "DEMO MODE"
            self.command_history.append(result)
            return result

        # Hardware transmission over active PySerial link
        try:
            payload = f"{clean_cmd}{COMMAND_LINE_ENDING}".encode("utf-8")
            self._serial_conn.write(payload)
            self._serial_conn.flush()

            # Read optional acknowledgment if ESP32 replies quickly
            ack_text = ""
            if getattr(self._serial_conn, "in_waiting", 0) > 0:
                ack_text = self._serial_conn.readline().decode("utf-8", errors="replace").strip()

            self.last_command = clean_cmd
            self.last_mode = "HARDWARE"
            self.last_error = None
            result = SerialActionResult(
                success=True,
                simulated=False,
                mode="HARDWARE",
                command=clean_cmd,
                port=self.port,
                baud_rate=self.baud_rate,
                response=ack_text or "SENT (No immediate serial ACK)",
                message=f"Sent '{clean_cmd}' to ESP32 on {self.port} ({self.baud_rate} baud).",
                timestamp=timestamp,
            )
            self.command_history.append(result)
            return result
        except Exception as exc:
            self.last_error = f"Serial write error on {self.port}: {exc}"
            self.disconnect()
            result = SerialActionResult(
                success=False,
                simulated=False,
                mode="HARDWARE",
                command=clean_cmd,
                port=None,
                baud_rate=None,
                response="",
                message=f"Serial write failed ({exc}). Port disconnected.",
                timestamp=timestamp,
            )
            self.command_history.append(result)
            return result

    def _send_via_mqtt(self, clean_cmd: str, timestamp: str) -> SerialActionResult:
        """Publish a command to the Wokwi virtual ESP32 through the MQTT broker."""
        target = f"{MQTT_BROKER}:{MQTT_PORT}/{MQTT_TOPIC}"
        if not PAHO_AVAILABLE:
            self.last_error = "paho-mqtt is not installed. Run: pip install paho-mqtt"
            return SerialActionResult(
                success=False, simulated=False, mode="WOKWI (MQTT)", command=clean_cmd,
                port=target, baud_rate=None, response="", message=self.last_error,
                timestamp=timestamp,
            )
        try:
            try:  # paho-mqtt 2.x
                client = mqtt_client.Client(mqtt_client.CallbackAPIVersion.VERSION2)
            except AttributeError:  # paho-mqtt 1.x
                client = mqtt_client.Client()
            client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
            client.loop_start()
            try:
                info = client.publish(MQTT_TOPIC, payload=clean_cmd, qos=1, retain=True)
                info.wait_for_publish(timeout=MQTT_TIMEOUT_SECONDS)
                if not info.is_published():
                    raise TimeoutError("broker did not confirm the message in time")
            finally:
                client.loop_stop()
                client.disconnect()
            self.last_command = clean_cmd
            self.last_mode = "WOKWI (MQTT)"
            self.last_error = None
            result = SerialActionResult(
                success=True, simulated=False, mode="WOKWI (MQTT)", command=clean_cmd,
                port=target, baud_rate=None, response="PUBLISHED",
                message=f"Published '{clean_cmd}' to Wokwi ESP32 via MQTT ({MQTT_TOPIC}).",
                timestamp=timestamp,
            )
            self.command_history.append(result)
            return result
        except Exception as exc:
            self.last_error = f"MQTT publish failed: {exc}"
            return SerialActionResult(
                success=False, simulated=False, mode="WOKWI (MQTT)", command=clean_cmd,
                port=target, baud_rate=None, response="", message=self.last_error,
                timestamp=timestamp,
            )
