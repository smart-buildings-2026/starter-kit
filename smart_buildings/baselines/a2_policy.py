"""A2: PID with demand-triggered recovery and minimal recovery guards.

This ablation deliberately leaves unoccupied PID actions unchanged. It adds
only recovery for guard violations, fast drift, and an approaching comfort
period whose estimated recovery time exceeds the available lookahead.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from smart_buildings.baselines.pid import PIDPolicy


class A2Policy(PIDPolicy):
    STEP_MINUTES = 5
    HYSTERESIS_K = 0.25
    EXIT_DWELL_STEPS = 6
    LOOKAHEAD_STEPS = 12
    SAFETY_MARGIN_STEPS = 6
    DEADLINE_REENTRY_COOLDOWN_STEPS = 12
    DRIFT_HORIZON_STEPS = 6
    RATE_WINDOW = 6
    EWMA_ALPHA = 0.2
    FALLBACK_RATE_K_PER_STEP = 0.01
    ESTIMATE_TTL_STEPS = 72

    def __init__(self, building_meta_data, action_spec, enable_recovery: bool = True):
        super().__init__(building_meta_data, action_spec)
        self.enable_recovery = bool(enable_recovery)
        self.field_names = list(building_meta_data["observation_field_names"])
        self.field_index = {name: i for i, name in enumerate(self.field_names)}
        self.comfort_soon_index = self.field_index.get("comfort_mode_soon")
        self.comfort_now_index = self.field_index.get("comfort_mode_now")
        self.occupancy_index = self.field_index.get("num_occupants")
        occupancy_meta = building_meta_data.get("occupancy_normalization")
        if self.occupancy_index is None:
            raise ValueError("A2 metadata is missing required observation field 'num_occupants'")
        if not isinstance(occupancy_meta, dict) or not {"offset", "scale"} <= occupancy_meta.keys():
            raise ValueError("A2 metadata must define occupancy_normalization.offset and .scale")
        self.occupancy_offset = float(occupancy_meta["offset"])
        self.occupancy_scale = float(occupancy_meta["scale"])
        if not np.isfinite(self.occupancy_offset) or not np.isfinite(self.occupancy_scale) or self.occupancy_scale <= 0:
            raise ValueError("A2 occupancy normalization metadata must be finite with positive scale")
        self.zone_indices = self._get_zone_indices()
        self.history = {zone: deque(maxlen=self.RATE_WINDOW + 1) for zone, _ in self.zone_indices}
        self.heating_rate = {zone: self.FALLBACK_RATE_K_PER_STEP for zone, _ in self.zone_indices}
        self.cooling_rate = {zone: self.FALLBACK_RATE_K_PER_STEP for zone, _ in self.zone_indices}
        self.rate_age = {zone: 0 for zone, _ in self.zone_indices}
        self.previous_temps = {}
        self.previous_action = None
        self.recovery_mode = False
        self.exit_count = 0
        self.recovery_entries = 0
        self.recovery_reasons = {"guard_violation": 0, "fast_drift": 0, "comfort_band": 0, "deadline": 0}
        self.stale_steps = 0
        self.cooldown_remaining = 0
        self.active_recovery_reasons = {"guard_violation": 0, "fast_drift": 0, "comfort_band": 0, "deadline": 0}
        self.current_recovery_reasons: set[str] = set()

        comfort_low, comfort_high = map(float, self.comfort_temp_window)
        self.target_low = min(comfort_low + self.HYSTERESIS_K, (comfort_low + comfort_high) / 2)
        self.target_high = max(comfort_high - self.HYSTERESIS_K, (comfort_low + comfort_high) / 2)
        self.guard_low = comfort_low - self.HYSTERESIS_K
        self.guard_high = comfort_high + self.HYSTERESIS_K

    def _get_zone_indices(self):
        result = {}
        self._zone_ahu_index = {}
        self._zone_ahu_temp_index = {}
        for ahu_index, controller in enumerate(self.ahu_controllers):
            for zone_id, obs_index, _ in controller["zones"]:
                result[zone_id] = obs_index
                self._zone_ahu_index[zone_id] = controller["run_discrete_idx"]
                self._zone_ahu_temp_index[zone_id] = controller["temp_idx"]
        return sorted(result.items())

    def _measure(self, obs):
        temps = {}
        signed_rates = {}
        for zone, index in self.zone_indices:
            temp = self._denormalize_zone_temp(float(obs[index]))
            samples = self.history[zone]
            if samples and zone in self.previous_temps:
                delta = temp - self.previous_temps[zone]
                ahu_index = self._zone_ahu_index[zone]
                if self.previous_action is not None and self.previous_action["discrete_action"][ahu_index] == 1:
                    # Prototype approximation: AHU command direction is used
                    # as a proxy for zone conditioning; zone reheat/damper
                    # response is not directly modeled here.
                    control = float(self.previous_action["continuous_action"][self._zone_ahu_temp_index[zone]])
                    if delta > 0 and control > 0:
                        key = self.heating_rate
                    elif delta < 0 and control < 0:
                        key = self.cooling_rate
                    else:
                        key = None
                    if key is not None:
                        old = key[zone]
                        key[zone] = (1 - self.EWMA_ALPHA) * old + self.EWMA_ALPHA * abs(delta)
                        self.rate_age[zone] = 0
                    else:
                        self.rate_age[zone] += 1
                else:
                    self.rate_age[zone] += 1
            else:
                self.rate_age[zone] += 1
            self.previous_temps[zone] = temp
            samples.append(temp)
            diffs = np.diff(np.asarray(samples, dtype=np.float64))
            signed_rates[zone] = float(np.median(diffs)) if len(diffs) else 0.0
            temps[zone] = temp
        return temps, signed_rates

    def _occupancy(self, obs):
        return max(0.0, float(obs[self.occupancy_index]) * self.occupancy_scale + self.occupancy_offset)

    def _recovery_demand(self, obs, temps, rates):
        comfort_soon = (
            self.comfort_soon_index is not None
            and float(obs[self.comfort_soon_index]) >= 0.5
        )
        needs = {}
        reasons = set()
        guard_violation = False
        fast_drift = False
        for zone, temp in temps.items():
            zone_guard = temp < self.guard_low or temp > self.guard_high
            guard_violation |= zone_guard
            prediction = temp + rates[zone] * self.DRIFT_HORIZON_STEPS
            fast_drift |= (self.guard_low <= temp <= self.guard_high) and (
                prediction < self.guard_low or prediction > self.guard_high
            )
            if temp < self.target_low:
                rate = self.heating_rate[zone]
                if self.rate_age[zone] > self.ESTIMATE_TTL_STEPS:
                    rate = self.FALLBACK_RATE_K_PER_STEP
                needs[zone] = (self.target_low - temp) / max(rate, self.FALLBACK_RATE_K_PER_STEP)
            elif temp > self.target_high:
                rate = self.cooling_rate[zone]
                if self.rate_age[zone] > self.ESTIMATE_TTL_STEPS:
                    rate = self.FALLBACK_RATE_K_PER_STEP
                needs[zone] = (temp - self.target_high) / max(rate, self.FALLBACK_RATE_K_PER_STEP)
            if zone_guard:
                reasons.add("guard_violation")
        if fast_drift:
            reasons.add("fast_drift")
        comfort_now = self.comfort_now_index is not None and float(obs[self.comfort_now_index]) >= 0.5
        # Occupancy represents an integer count; tolerate float32 inverse-
        # normalization error while still separating zero from one occupant.
        occupied = self._occupancy(obs) >= 0.5
        comfort_low, comfort_high = map(float, self.comfort_temp_window)
        comfort_violation = comfort_now and occupied and any(
            temp < comfort_low or temp > comfort_high for temp in temps.values()
        )
        if comfort_violation:
            reasons.add("comfort_band")
        recovery_steps = max(needs.values(), default=0.0)
        too_slow = bool(
            comfort_soon and needs
            and recovery_steps + self.SAFETY_MARGIN_STEPS >= self.LOOKAHEAD_STEPS
        )
        if too_slow:
            reasons.add("deadline")
        return guard_violation or fast_drift or comfort_violation or too_slow, needs, fast_drift, reasons

    @staticmethod
    def _worst_recovery_steps(needs: dict[str, float]) -> float:
        """Return the slowest zone estimate, or zero when no zone needs recovery."""
        return max(needs.values(), default=0.0)

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        temps, signed_rates = self._measure(obs)
        should_recover, needs, fast_drift, reasons = self._recovery_demand(obs, temps, signed_rates)

        deadline_cooldown_active = self.cooldown_remaining > 0
        if deadline_cooldown_active:
            self.cooldown_remaining -= 1
        if not self.recovery_mode and deadline_cooldown_active:
            reasons.discard("deadline")
            should_recover = bool(reasons)
        if self.enable_recovery:
            for reason in reasons:
                self.active_recovery_reasons[reason] += 1

            if self.recovery_mode:
                if not needs and not fast_drift:
                    self.exit_count += 1
                    if self.exit_count >= self.EXIT_DWELL_STEPS:
                        self.recovery_mode = False
                        self.exit_count = 0
                        if "deadline" in self.current_recovery_reasons:
                            self.cooldown_remaining = self.DEADLINE_REENTRY_COOLDOWN_STEPS
                        self.current_recovery_reasons.clear()
                else:
                    self.exit_count = 0
            elif should_recover:
                self.recovery_mode = True
                self.recovery_entries += 1
                self.exit_count = 0
                self.current_recovery_reasons = set(reasons)
                for reason in reasons:
                    self.recovery_reasons[reason] += 1

        previous_comfort = self.comfort_temp_window
        previous_eco = self.eco_temp_window
        try:
            if self.recovery_mode:
                self.comfort_temp_window = (self.target_low, self.target_high)
                self.eco_temp_window = (self.target_low, self.target_high)
            action = super().get_action(obs)
        finally:
            self.comfort_temp_window = previous_comfort
            self.eco_temp_window = previous_eco
        if "continuous_action" not in action or "discrete_action" not in action:
            raise ValueError("A2 action must contain continuous_action and discrete_action")
        continuous_spec = self.action_spec["continuous_action"]
        discrete_spec = self.action_spec["discrete_action"]
        continuous = np.asarray(action["continuous_action"], dtype=np.float32)
        discrete = np.asarray(action["discrete_action"], dtype=np.int32)
        continuous_shape = tuple(getattr(continuous_spec, "shape", np.shape(continuous_spec)))
        discrete_shape = tuple(getattr(discrete_spec, "shape", np.shape(discrete_spec)))
        if continuous.shape != continuous_shape:
            raise ValueError(f"A2 continuous action shape {continuous.shape}; expected {continuous_shape}")
        if discrete.shape != discrete_shape:
            raise ValueError(f"A2 discrete action shape {discrete.shape}; expected {discrete_shape}")
        if not np.all(np.isfinite(continuous)) or np.any((continuous < -1) | (continuous > 1)):
            raise ValueError("A2 produced invalid continuous action values")
        if np.any((discrete != 0) & (discrete != 1)):
            raise ValueError("A2 produced invalid discrete action values")
        self.previous_action = {"continuous_action": continuous.copy(), "discrete_action": discrete.copy()}
        if any(age > self.ESTIMATE_TTL_STEPS for age in self.rate_age.values()):
            self.stale_steps += 1
        return {"continuous_action": continuous, "discrete_action": discrete}
