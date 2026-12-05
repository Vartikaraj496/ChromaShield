"""
Module C: Decision-Making Logic.

Converts terrain AI predictions into electrochromic textile commands
using a confidence threshold and state-change deduplication so commands
are only transmitted when the target state actually changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from config import (
    COMMAND_MAP,
    DEFAULT_CONFIDENCE_THRESHOLD,
    TERRAIN_PROFILES,
    UNCERTAIN_PROFILE,
)


@dataclass
class DecisionResult:
    """Structured output returned by CamouflageDecisionEngine.evaluate()."""

    predicted_class: str
    confidence: float
    threshold: float
    meets_threshold: bool
    selected_color_name: str
    selected_color_hex: str
    command: Optional[str]
    previous_state: Optional[str]
    current_state: Optional[str]
    state_changed: bool
    should_send_command: bool
    reason: str


class CamouflageDecisionEngine:
    """
    Stateful decision controller for ChromaShield.

    Rules:
    - vegetation -> GREEN command
    - sand -> SAND command
    - Predictions below confidence_threshold hold the previous state.
    - A new command is marked for sending ONLY when the active terrain state changes.
    """

    def __init__(
        self,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        command_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self.confidence_threshold = self._validate_threshold(confidence_threshold)
        self.command_map: Dict[str, str] = dict(command_map or COMMAND_MAP)
        self.current_state: Optional[str] = None

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0.")
        return float(threshold)

    def set_threshold(self, threshold: float) -> None:
        """Update the confidence threshold (0.0 to 1.0)."""
        self.confidence_threshold = self._validate_threshold(threshold)

    def reset(self) -> None:
        """Clear the remembered camouflage state."""
        self.current_state = None

    def set_manual_state(self, command: str) -> str:
        """
        Synchronize internal state when a user clicks a manual GREEN/SAND test button.
        Returns the matching terrain key if found, else the uppercase command.
        """
        normalized_cmd = command.strip().upper()
        for terrain_key, mapped_cmd in self.command_map.items():
            if mapped_cmd.upper() == normalized_cmd:
                self.current_state = terrain_key
                return terrain_key
        return normalized_cmd

    def evaluate(self, predicted_class: str, confidence: float) -> DecisionResult:
        """
        Evaluate a classification result and decide whether to issue a new command.
        """
        terrain_key = predicted_class.strip().lower()
        if terrain_key not in self.command_map:
            raise ValueError(
                f"Unknown terrain class '{predicted_class}'. "
                f"Expected one of: {list(self.command_map.keys())}"
            )

        confidence = max(0.0, min(1.0, float(confidence)))
        previous_state = self.current_state
        meets_threshold = confidence >= self.confidence_threshold

        if not meets_threshold:
            active_profile = (
                TERRAIN_PROFILES[previous_state]
                if previous_state in TERRAIN_PROFILES
                else UNCERTAIN_PROFILE
            )
            return DecisionResult(
                predicted_class=terrain_key,
                confidence=confidence,
                threshold=self.confidence_threshold,
                meets_threshold=False,
                selected_color_name=active_profile["fabric_color_name"],
                selected_color_hex=active_profile["color_hex"],
                command=None,
                previous_state=previous_state,
                current_state=previous_state,
                state_changed=False,
                should_send_command=False,
                reason=(
                    f"Confidence {confidence * 100:.1f}% is below threshold "
                    f"{self.confidence_threshold * 100:.1f}%. Holding previous state "
                    f"({previous_state.upper() if previous_state else 'STANDBY'})."
                ),
            )

        command = self.command_map[terrain_key]
        profile = TERRAIN_PROFILES[terrain_key]
        state_changed = terrain_key != previous_state

        if state_changed:
            self.current_state = terrain_key
            prev_label = previous_state.upper() if previous_state else "STANDBY"
            reason = (
                f"State changed from {prev_label} to {terrain_key.upper()} "
                f"({confidence * 100:.1f}% >= {self.confidence_threshold * 100:.1f}%). "
                f"Command '{command}' queued."
            )
        else:
            reason = (
                f"Terrain remains {terrain_key.upper()} ({confidence * 100:.1f}%). "
                f"Command '{command}' suppressed to avoid duplicate serial writes."
            )

        return DecisionResult(
            predicted_class=terrain_key,
            confidence=confidence,
            threshold=self.confidence_threshold,
            meets_threshold=True,
            selected_color_name=profile["fabric_color_name"],
            selected_color_hex=profile["color_hex"],
            command=command,
            previous_state=previous_state,
            current_state=self.current_state,
            state_changed=state_changed,
            should_send_command=state_changed,
            reason=reason,
        )
