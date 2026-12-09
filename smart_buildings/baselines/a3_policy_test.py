"""Unit tests for the A3 band supervisor."""

import unittest

import numpy as np

from smart_buildings.baselines.a3_policy import A3Policy
from smart_buildings.baselines.pid import PIDPolicy

FIELDS = [
    "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
    "VAV_1_zone_air_temperature_sensor", "comfort_mode_now", "comfort_mode_soon",
    "num_occupants",
]
SPEC = {"continuous_action": np.empty(6), "discrete_action": np.empty(2)}


def _metadata():
    return {
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 298.0),
        "morning_start_hour": 6,
        "evening_start_hour": 19,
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
        "observation_field_names": FIELDS,
        "ahu_zone_assignments": {"ahu_1": ["room_1"]},
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0}
        },
    }


def _obs(temp_k=295.0, now=0.0, soon=0.0, occupants_raw=0.0, hour=10):
    angle = 2 * np.pi * hour / 24
    return np.array(
        [np.sin(angle), np.cos(angle), 0.0, 1.0, (temp_k - 295.0) / 5.0, now, soon, occupants_raw],
        dtype=np.float32,
    )


class A3PolicyTest(unittest.TestCase):
    def test_pid_equivalence(self):
        a3 = A3Policy(_metadata(), SPEC, base="pid", band_policy="schedule",
                      comfort_margin_k=0.0, smoothing_alpha=1.0)
        pid = PIDPolicy(_metadata(), SPEC)
        for temp, hour in [(290.0, 10), (299.5, 10), (295.0, 2), (287.0, 2), (293.9, 12)]:
            a, b = a3.get_action(_obs(temp, hour=hour)), pid.get_action(_obs(temp, hour=hour))
            np.testing.assert_allclose(a["continuous_action"], b["continuous_action"], atol=1e-6)
            np.testing.assert_array_equal(a["discrete_action"], b["discrete_action"])

    def test_occupancy_decoding_both_encodings(self):
        a3 = A3Policy(_metadata(), SPEC)
        self.assertFalse(a3._occupied(_obs(occupants_raw=0.0)))           # raw, empty
        self.assertTrue(a3._occupied(_obs(occupants_raw=3.0)))            # raw, 3 people
        self.assertFalse(a3._occupied(_obs(occupants_raw=-125 / 126)))    # C=125, empty
        self.assertTrue(a3._occupied(_obs(occupants_raw=(300 - 125) / 126)))

    def test_comfort_always_targets_inner_band(self):
        a3 = A3Policy(_metadata(), SPEC, band_policy="comfort_always")
        mode, band = a3._select_band(_obs(now=0.0))
        self.assertEqual(mode, "COMFORT")
        self.assertEqual(band, (294.25, 296.75))

    def test_occupancy_policy_modes(self):
        a3 = A3Policy(_metadata(), SPEC, band_policy="occupancy", departure_dwell_steps=2)
        self.assertEqual(a3._select_band(_obs(now=0, soon=0))[0], "SETBACK")
        self.assertEqual(a3._select_band(_obs(now=0, soon=1))[0], "PRECONDITION")
        self.assertEqual(a3._select_band(_obs(now=1, occupants_raw=0))[0], "AWAITING")
        self.assertEqual(a3._select_band(_obs(now=1, occupants_raw=5))[0], "OCCUPIED")
        self.assertEqual(a3._select_band(_obs(now=1, occupants_raw=0))[0], "AWAITING")
        self.assertEqual(a3._select_band(_obs(now=1, occupants_raw=0))[0], "DEPARTED")
        self.assertEqual(a3._select_band(_obs(now=0))[1], (289.0, 298.0))

    def test_setback_band_is_clipped_to_eco(self):
        a3 = A3Policy(_metadata(), SPEC, band_policy="occupancy", setback_k=2.0)
        self.assertEqual(a3._setback_band(), (292.0, 298.0))

    def test_smoothing_and_action_contract(self):
        a3 = A3Policy(_metadata(), SPEC, smoothing_alpha=0.5)
        first = a3.get_action(_obs(285.0))["continuous_action"].copy()
        second = a3.get_action(_obs(296.0))["continuous_action"]
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.all(np.abs(second) <= 1.0))
        self.assertFalse(np.allclose(first, second))

    def test_zone_actions_can_skip_smoothing(self):
        a3 = A3Policy(_metadata(), SPEC, smoothing_alpha=0.1, smooth_zone_actions=False)
        a3.get_action(_obs(285.0))
        out = a3.get_action(_obs(295.5))["continuous_action"]
        # Zone in band: unsmoothed damper goes straight to its floor (-1).
        self.assertEqual(float(out[4]), -1.0)


if __name__ == "__main__":
    unittest.main()
