/*
  ChromaShield ESP32 Firmware Template (Placeholder for Hardware Teammate)
  ------------------------------------------------------------------------
  Receives newline-terminated commands over USB Serial at 115200 baud:
    - "GREEN" -> Drive external polarity circuit for Vegetation/Green state
    - "SAND"  -> Drive external polarity circuit for Sand/Dry state

  SAFETY NOTE:
  Never connect the PANI textile directly to GPIO pins without your external
  current-limiting / H-bridge polarity driver circuit. Adjust pins, timing,
  and voltage pulse durations to match your hardware teammate's circuit design.
*/

#include <Arduino.h>

// Placeholder output pins connected to the external polarity driver (e.g. H-bridge)
const int DRIVER_IN1 = 26;
const int DRIVER_IN2 = 27;
const int STATUS_LED = 2;  // Built-in ESP32 LED on many dev boards

String currentState = "STANDBY";

void applyGreenState() {
  // Placeholder polarity A: verify truth table with your external H-bridge driver
  digitalWrite(DRIVER_IN1, HIGH);
  digitalWrite(DRIVER_IN2, LOW);
  digitalWrite(STATUS_LED, HIGH);
  currentState = "GREEN";
  Serial.println("ACK:GREEN");
}

void applySandState() {
  // Placeholder polarity B: verify truth table with your external H-bridge driver
  digitalWrite(DRIVER_IN1, LOW);
  digitalWrite(DRIVER_IN2, HIGH);
  digitalWrite(STATUS_LED, LOW);
  currentState = "SAND";
  Serial.println("ACK:SAND");
}

void setup() {
  Serial.begin(115200);
  pinMode(DRIVER_IN1, OUTPUT);
  pinMode(DRIVER_IN2, OUTPUT);
  pinMode(STATUS_LED, OUTPUT);

  // Safe neutral startup
  digitalWrite(DRIVER_IN1, LOW);
  digitalWrite(DRIVER_IN2, LOW);
  Serial.println("READY:CHROMASHIELD_ESP32");
}

void loop() {
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    cmd.toUpperCase();

    if (cmd == "GREEN") {
      applyGreenState();
    } else if (cmd == "SAND") {
      applySandState();
    } else if (cmd.length() > 0) {
      Serial.println("ERR:UNKNOWN_CMD:" + cmd);
    }
  }
}
