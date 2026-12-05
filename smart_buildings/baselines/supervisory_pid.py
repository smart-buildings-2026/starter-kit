"""Occupancy-aware supervisory layer around the shipped PID controller.

This is the first executable version of the architecture in
``PROPOSED_ARCHITECTURE.md``.  The PID loop remains the low-level controller;
this class adds explicit mode state, recovery hysteresis, directional
recovery estimates, and a conservative empty-building mode.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from smart_buildings.baselines.pid import PIDPolicy


class SupervisoryPIDPolicy(PIDPolicy):
    """PID controller with an occupancy/schedule supervisory state machine."""

    name = "transfer"

    STEP_MINUTES = 5.0
    OCCUPANCY_NORMALIZATION_CONSTANT = 125.0

    # Prototype values from the architecture document.
    OCCUPANCY_THRESHOLD = 1.0
    COMFORT_HYSTERESIS_K = 0.25
    MODE_DWELL_STEPS = 12
    RECOVERY_EXIT_DWELL_STEPS = 6
    MINIMUM_RATE_K_PER_STEP = 0.01
    FALLBACK_HEATING_RATE_K_PER_STEP = 0.01
    FALLBACK_COOLING_RATE_K_PER_STEP = 0.01
    ESTIMATE_TTL_STEPS = 72
    LOOKAHEAD_STEPS = 12
    SAFETY_MARGIN_STEPS = 12
    DRIFT_HORIZON_STEPS = 6
    EWMA_ALPHA = 0.20
    RATE_MEDIAN_WINDOW_N = 6
    RAMP_STEPS = 6

    def __init__(self, building_meta_data, action_spec) -> None:
        super().__init__(building_meta_data, action_spec)

        self.field_names = list(building_meta_data["observation_field_names"])
        self.field_index = {name: i for i, name in enumerate(self.field_names)}
        self.occupancy_index = self.field_index.get("num_occupants")
        self.comfort_now_index = self.field_index.get("comfort_mode_now")
        self.comfort_soon_index = self.field_index.get("comfort_mode_soon")

        self.occupancy_normalization_constant = float(
            building_meta_data.get(
                "occupancy_normalization_constant",
                self.OCCUPANCY_NORMALIZATION_CONSTANT,
            )
        )

        self.recovery_target_low = (
            float(self.comfort_temp_window[0]) + self.COMFORT_HYSTERESIS_K
        )
        self.recovery_target_high = (
            float(self.comfort_temp_window[1]) - self.COMFORT_HYSTERESIS_K
        )
        if self.recovery_target_low >= self.recovery_target_high:
            midpoint = float(np.mean(self.comfort_temp_window))
            self.recovery_target_low = midpoint
            self.recovery_target_high = midpoint

        self._zone_obs_indices = self._collect_zone_observation_indices()
        self._temperature_history = {
            zone_id: deque(maxlen=self.RATE_MEDIAN_WINDOW_N + 1)
            for zone_id, _ in self._zone_obs_indices
        }
        self._heating_rates = {
            zone_id: self.FALLBACK_HEATING_RATE_K_PER_STEP
            for zone_id, _ in self._zone_obs_indices
        }
        self._cooling_rates = {
            zone_id: self.FALLBACK_COOLING_RATE_K_PER_STEP
            for zone_id, _ in self._zone_obs_indices
        }
        self._rate_age = {zone_id: 0 for zone_id, _ in self._zone_obs_indices}

        self.current_mode: str | None = None
        self.recovery_exit_count = 0
        self.recovery_entry_count = 0
        self.mode_age = 0
        self._last_continuous: np.ndarray | None = None

    def _collect_zone_observation_indices(self) -> list[tuple[str, int]]:
        """Collect one temperature observation index per VAV zone."""
        zones: dict[str, int] = {}
        for controller in self.ahu_controllers:
            for vav_id, obs_idx, _ in controller["zones"]:
                zones[vav_id] = obs_idx
        return sorted(zones.items())

    def _observation_value(self, obs: np.ndarray, field: str, default: float) -> float:
        index = self.field_index.get(field)
        if index is None:
            return default
        return float(obs[index])

    def _occupancy(self, obs: np.ndarray) -> float:
        if self.occupancy_index is None:
            return 0.0
        normalized = float(obs[self.occupancy_index])
        constant = self.occupancy_normalization_constant
        return max(0.0, normalized * (constant + 1.0) + constant)

    def _comfort_flags(self, obs: np.ndarray) -> tuple[bool, bool]:
        comfort_now = bool(
            self.comfort_now_index is not None
            and float(obs[self.comfort_now_index]) >= 0.5
        )
        comfort_soon = bool(
            self.comfort_soon_index is not None
            and float(obs[self.comfort_soon_index]) >= 0.5
        )
        return comfort_now, comfort_soon

    def _zone_temperatures(self, obs: np.ndarray) -> dict[str, float]:
        return {
            zone_id: self._denormalize_zone_temp(obs[index])
            for zone_id, index in self._zone_obs_indices
        }

    def _update_temperature_model(self, temperatures: dict[str, float]) -> None:
        for zone_id, temperature in temperatures.items():
            history = self._temperature_history[zone_id]
            if history:
                delta = temperature - history[-1]
                if delta > 0.0:
                    old = self._heating_rates[zone_id]
                    self._heating_rates[zone_id] = (
                        (1.0 - self.EWMA_ALPHA) * old
                        + self.EWMA_ALPHA * delta
                    )
                elif delta < 0.0:
                    old = self._cooling_rates[zone_id]
                    self._cooling_rates[zone_id] = (
                        (1.0 - self.EWMA_ALPHA) * old
                        + self.EWMA_ALPHA * abs(delta)
                    )
                self._rate_age[zone_id] = 0
            else:
                self._rate_age[zone_id] += 1
            history.append(temperature)

    def _signed_rate(self, zone_id: str) -> float:
        history = self._temperature_history[zone_id]
        if len(history) < 2:
            return 0.0
        deltas = np.diff(np.asarray(history, dtype=np.float64))
        return float(np.median(deltas))

    def _guard_bounds(self) -> tuple[float, float]:
        return (
            float(self.comfort_temp_window[0]) - self.COMFORT_HYSTERESIS_K,
            float(self.comfort_temp_window[1]) + self.COMFORT_HYSTERESIS_K,
        )

    def _zone_flags(self, temperatures: dict[str, float]) -> dict[str, bool]:
        comfort_low, comfort_high = map(float, self.comfort_temp_window)
        guard_low, guard_high = self._guard_bounds()
        return {
            "comfort_band_violation": any(
                temperature < comfort_low or temperature > comfort_high
                for temperature in temperatures.values()
            ),
            "guard_violation": any(
                temperature < guard_low or temperature > guard_high
                for temperature in temperatures.values()
            ),
            "fast_drift": any(
                temperature + self._signed_rate(zone_id) * self.DRIFT_HORIZON_STEPS
                < guard_low
                or temperature + self._signed_rate(zone_id) * self.DRIFT_HORIZON_STEPS
                > guard_high
                for zone_id, temperature in temperatures.items()
            ),
        }

    def _zones_needing_recovery(self, temperatures: dict[str, float]) -> set[str]:
        return {
            zone_id
            for zone_id, temperature in temperatures.items()
            if temperature < self.recovery_target_low
            or temperature > self.recovery_target_high
        }

    def _recovery_steps(
        self,
        temperatures: dict[str, float],
        zones: set[str],
    ) -> float:
        estimates: list[float] = []
        for zone_id in zones:
            temperature = temperatures[zone_id]
            if temperature < self.recovery_target_low:
                target = self.recovery_target_low
                rate = max(
                    self._heating_rates[zone_id],
                    self.FALLBACK_HEATING_RATE_K_PER_STEP,
                    self.MINIMUM_RATE_K_PER_STEP,
                )
            else:
                target = self.recovery_target_high
                rate = max(
                    self._cooling_rates[zone_id],
                    self.FALLBACK_COOLING_RATE_K_PER_STEP,
                    self.MINIMUM_RATE_K_PER_STEP,
                )
            estimates.append(abs(target - temperature) / rate)
        return max(estimates, default=0.0)

    def _compute_normal_mode(self, occupancy: float, comfort_now: bool) -> str:
        if comfort_now and occupancy >= self.OCCUPANCY_THRESHOLD:
            return "OCCUPIED"
        if occupancy < self.OCCUPANCY_THRESHOLD:
            return "EMPTY_SAFE"
        return "UNOCCUPIED_ECO"

    def _select_mode(self, obs: np.ndarray) -> str:
        occupancy = self._occupancy(obs)
        comfort_now, comfort_soon = self._comfort_flags(obs)
        temperatures = self._zone_temperatures(obs)
        self._update_temperature_model(temperatures)

        flags = self._zone_flags(temperatures)
        zones = self._zones_needing_recovery(temperatures)
        recovery_steps = self._recovery_steps(temperatures, zones)
        recovery_is_too_slow = bool(
            comfort_soon
            and zones
            and recovery_steps + self.SAFETY_MARGIN_STEPS >= self.LOOKAHEAD_STEPS
        )

        normal_mode = self._compute_normal_mode(occupancy, comfort_now)
        emergency_recovery = flags["guard_violation"] or flags["fast_drift"]
        comfort_recovery = comfort_now and occupancy >= self.OCCUPANCY_THRESHOLD and flags[
            "comfort_band_violation"
        ]
        deadline_recovery = comfort_soon and recovery_is_too_slow

        if self.current_mode == "RECOVERY":
            recovery_exit = (
                not zones
                and not flags["fast_drift"]
            )
            if recovery_exit:
                self.recovery_exit_count += 1
                if self.recovery_exit_count >= self.RECOVERY_EXIT_DWELL_STEPS:
                    candidate = normal_mode
                    self.recovery_exit_count = 0
                else:
                    candidate = "RECOVERY"
            else:
                self.recovery_exit_count = 0
                candidate = "RECOVERY"
        elif emergency_recovery or comfort_recovery or deadline_recovery:
            self.recovery_exit_count = 0
            candidate = "RECOVERY"
        else:
            self.recovery_exit_count = 0
            candidate = normal_mode

        if self.current_mode is None:
            self.current_mode = candidate
            self.mode_age = 0
        elif candidate == self.current_mode:
            self.mode_age += 1
        elif candidate == "RECOVERY":
            # Safety/recovery entry is immediate; dwell never blocks it.
            self.current_mode = candidate
            self.mode_age = 0
        elif self.mode_age >= self.MODE_DWELL_STEPS:
            self.current_mode = candidate
            self.mode_age = 0
        else:
            self.mode_age += 1

        if self.current_mode == "RECOVERY" and candidate == "RECOVERY":
            # Count only actual entries, not every step spent in RECOVERY.
            # The first selected mode is also counted if it starts in recovery.
            previous_mode = getattr(self, "_counted_mode", None)
            if previous_mode != "RECOVERY":
                self.recovery_entry_count += 1
            self._counted_mode = "RECOVERY"
        else:
            self._counted_mode = self.current_mode

        return self.current_mode

    def _pid_action_for_mode(self, obs: np.ndarray, mode: str) -> dict[str, np.ndarray]:
        old_comfort = self.comfort_temp_window
        old_eco = self.eco_temp_window
        try:
            if mode == "RECOVERY":
                target = (self.recovery_target_low, self.recovery_target_high)
                self.comfort_temp_window = target
                self.eco_temp_window = target
            elif mode in {"EMPTY_SAFE", "UNOCCUPIED_ECO"}:
                self.comfort_temp_window = self.eco_temp_window
            return super().get_action(obs)
        finally:
            self.comfort_temp_window = old_comfort
            self.eco_temp_window = old_eco

    def _ramp_action(self, action: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        continuous = np.asarray(action["continuous_action"], dtype=np.float32)
        discrete = np.asarray(action["discrete_action"], dtype=np.int32)
        if self._last_continuous is None:
            self._last_continuous = continuous.copy()
            return {"continuous_action": continuous, "discrete_action": discrete}

        alpha = min(1.0, 1.0 / max(1, self.RAMP_STEPS))
        blended = (1.0 - alpha) * self._last_continuous + alpha * continuous
        blended = np.clip(blended, -1.0, 1.0).astype(np.float32)
        self._last_continuous = blended.copy()
        return {"continuous_action": blended, "discrete_action": discrete}

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        mode = self._select_mode(obs)
        action = self._pid_action_for_mode(obs, mode)
        return self._ramp_action(action)
