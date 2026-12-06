"""Focused regression tests for A2 recovery controls."""

import unittest

import numpy as np

from smart_buildings.baselines.a2_policy import A2Policy
from smart_buildings.baselines.pid import PIDPolicy


def _metadata(include_occupancy=True, include_normalizer=True):
    fields = [
        "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
        "VAV_1_zone_air_temperature_sensor", "comfort_mode_now", "comfort_mode_soon",
    ]
    if include_occupancy:
        fields.append("num_occupants")
    result = {
        "comfort_temp_window": (290.0, 300.0),
        "eco_temp_window": (285.0, 305.0),
        "morning_start_hour": 8,
        "evening_start_hour": 18,
        "n_discrete_action": 2,
        "n_continuous_action": 6,
        "temp_indices": [0],
        "pressure_indices": [1, 2],
        "water_indices": [2],
        "recirculation_indices": [3],
        "zone_action_indices": {
            "VAV_1": {
                "supply_air_damper_percentage_command": 4,
                "reheat_valve_percentage_command": 5,
            }
        },
        "observation_field_names": fields,
        "ahu_zone_assignments": {"ahu_1": ["room_1"]},
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0}
        },
    }
    if include_normalizer:
        result["occupancy_normalization"] = {"offset": 125.0, "scale": 126.0}
    return result


def _observation(temp_k=295.0, comfort_soon=0.0, comfort_now=0.0, occupants=0.0):
    obs = np.array([0.0, 1.0, 0.0, 1.0, (temp_k - 295.0) / 5.0, comfort_now, comfort_soon], dtype=np.float32)
    return np.append(obs, (occupants - 125.0) / 126.0).astype(np.float32)


class A2PolicyTest(unittest.TestCase):
    def _policy(self, **kwargs):
        return A2Policy(_metadata(), {"continuous_action": np.empty(6), "discrete_action": np.empty(2)}, **kwargs)

    def test_missing_occupancy_metadata_raises(self):
        with self.assertRaisesRegex(ValueError, "num_occupants"):
            A2Policy(_metadata(include_occupancy=False), {"continuous_action": np.empty(6), "discrete_action": np.empty(2)})
        with self.assertRaisesRegex(ValueError, "occupancy_normalization"):
            A2Policy(_metadata(include_normalizer=False), {"continuous_action": np.empty(6), "discrete_action": np.empty(2)})

    def test_occupancy_normalizer_round_trip_for_zero_one_two(self):
        policy = self._policy()
        for expected in (0.0, 1.0, 2.0):
            obs = _observation(occupants=expected)
            self.assertAlmostEqual(policy._occupancy(obs), expected, delta=1e-5)

    def test_occupancy_threshold_tolerates_float32_error(self):
        policy = self._policy()
        # Slight negative round-trip error around one occupant must remain occupied.
        obs = _observation(occupants=1.0)
        obs[policy.occupancy_index] = np.nextafter(obs[policy.occupancy_index], np.float32(-np.inf))
        self.assertGreaterEqual(policy._occupancy(obs), 0.5)

    def test_recovery_disabled_matches_pid_and_does_not_count(self):
        metadata = _metadata()
        spec = {"continuous_action": np.empty(6), "discrete_action": np.empty(2)}
        policy = A2Policy(metadata, spec, enable_recovery=False)
        pid = PIDPolicy(metadata, spec)
        action_a2 = policy.get_action(_observation(temp_k=288.0, comfort_soon=1.0))
        action_pid = pid.get_action(_observation(temp_k=288.0, comfort_soon=1.0))
        np.testing.assert_allclose(action_a2["continuous_action"], action_pid["continuous_action"], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(action_a2["discrete_action"], action_pid["discrete_action"])
        self.assertEqual(policy.recovery_entries, 0)
        self.assertFalse(any(policy.recovery_reasons.values()))
        self.assertFalse(any(policy.active_recovery_reasons.values()))

    def test_enabled_without_recovery_matches_pid(self):
        metadata = _metadata()
        spec = {"continuous_action": np.empty(6), "discrete_action": np.empty(2)}
        policy = A2Policy(metadata, spec)
        pid = PIDPolicy(metadata, spec)
        action_a2 = policy.get_action(_observation())
        action_pid = pid.get_action(_observation())
        np.testing.assert_allclose(action_a2["continuous_action"], action_pid["continuous_action"], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(action_a2["discrete_action"], action_pid["discrete_action"])

    def test_guard_and_occupied_comfort_violation_enter_recovery_immediately(self):
        policy = self._policy()
        policy.get_action(_observation(temp_k=289.0))
        self.assertTrue(policy.recovery_mode)
        occupied_policy = self._policy()
        occupied_policy.get_action(_observation(temp_k=289.9, comfort_now=1.0, occupants=1.0))
        self.assertTrue(occupied_policy.recovery_mode)
        self.assertEqual(occupied_policy.recovery_reasons["comfort_band"], 1)

    def test_estimated_deadline_recovery_uses_margin_threshold(self):
        policy = self._policy()
        obs = _observation(temp_k=290.18, comfort_soon=1.0)
        temps, rates = policy._measure(obs)
        should_recover, needs, _, reasons = policy._recovery_demand(obs, temps, rates)
        self.assertGreaterEqual(max(needs.values()) + policy.SAFETY_MARGIN_STEPS, policy.LOOKAHEAD_STEPS)
        self.assertTrue(should_recover)
        self.assertIn("deadline", reasons)
        policy = self._policy()
        obs = _observation(temp_k=290.24, comfort_soon=1.0)
        temps, rates = policy._measure(obs)
        should_recover, _, _, reasons = policy._recovery_demand(obs, temps, rates)
        self.assertFalse(should_recover)
        self.assertNotIn("deadline", reasons)

    def test_empty_recovery_set_has_zero_worst_zone_time(self):
        self.assertEqual(A2Policy._worst_recovery_steps({}), 0.0)

    def test_worst_zone_aggregation_uses_slowest_zone(self):
        self.assertEqual(A2Policy._worst_recovery_steps({"zone_a": 3.0, "zone_b": 9.5}), 9.5)

    def test_stale_rate_uses_directional_fallback(self):
        policy = self._policy()
        policy.rate_age["VAV_1"] = policy.ESTIMATE_TTL_STEPS + 1
        policy.heating_rate["VAV_1"] = 0.5
        obs = _observation(temp_k=290.0, comfort_soon=1.0)
        temps, rates = policy._measure(obs)
        _, needs, _, _ = policy._recovery_demand(obs, temps, rates)
        expected = (policy.target_low - 290.0) / policy.FALLBACK_RATE_K_PER_STEP
        self.assertAlmostEqual(needs["VAV_1"], expected, delta=1e-4)
        self.assertGreater(policy.rate_age["VAV_1"], policy.ESTIMATE_TTL_STEPS)

    def test_deadline_exit_cooldown_blocks_deadline_but_guard_bypasses(self):
        policy = self._policy()
        policy.recovery_mode = True
        policy.current_recovery_reasons = {"deadline"}
        for _ in range(policy.EXIT_DWELL_STEPS):
            policy.get_action(_observation())
        self.assertFalse(policy.recovery_mode)
        self.assertEqual(policy.cooldown_remaining, policy.DEADLINE_REENTRY_COOLDOWN_STEPS)
        for step in range(policy.DEADLINE_REENTRY_COOLDOWN_STEPS):
            policy.get_action(_observation(temp_k=290.18, comfort_soon=float(step % 2)))
            self.assertFalse(policy.recovery_mode)
        policy.get_action(_observation(temp_k=289.0, comfort_soon=0.0))
        self.assertTrue(policy.recovery_mode)

    def test_guard_exit_does_not_start_deadline_cooldown(self):
        policy = self._policy()
        policy.recovery_mode = True
        policy.current_recovery_reasons = {"guard_violation"}
        for _ in range(policy.EXIT_DWELL_STEPS):
            policy.get_action(_observation())
        self.assertFalse(policy.recovery_mode)
        self.assertEqual(policy.cooldown_remaining, 0)

    def test_target_low_oscillation_does_not_chatter(self):
        policy = self._policy()
        policy.recovery_mode = True
        for temp in [290.24, 290.26] * 8:
            policy.get_action(_observation(temp_k=temp))
            self.assertTrue(policy.recovery_mode)
        self.assertEqual(policy.recovery_entries, 0)


if __name__ == "__main__":
    unittest.main()
