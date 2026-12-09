"""Unit tests for the A4 zone-level dual-max controller."""

import unittest

import numpy as np

from smart_buildings.baselines.a4_policy import A4_VARIANTS, A4Policy

FIELDS = [
    "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
    "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
    "ahs_ahu_1_outside_air_temperature_sensor",
    "comfort_mode_now", "comfort_mode_soon", "num_occupants",
]
# continuous: 0 SAT, 1 static pressure, 2 recirculation, 3 water dP, 4 water temp,
#             5/6 VAV_1 damper/reheat, 7/8 VAV_2 damper/reheat
SPEC = {"continuous_action": np.empty(9), "discrete_action": np.empty(2)}
D1, R1, D2, R2 = 5, 6, 7, 8


def _metadata():
    return {
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 298.0),
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "n_discrete_action": 2,
        "n_continuous_action": 9,
        "temp_indices": [0],
        "pressure_indices": [1, 3],
        "water_indices": [4],
        "recirculation_indices": [2],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": D1, "reheat_valve_percentage_command": R1},
            "VAV_2": {"supply_air_damper_percentage_command": D2, "reheat_valve_percentage_command": R2},
        },
        "observation_field_names": FIELDS,
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "outside_air_temperature_sensor": {"sample_mean": 285.0, "sample_std": 10.0},
        },
    }


def _obs(t1=295.5, t2=295.5, t_out=285.0, now=1.0):
    return np.array([0.0, 1.0, 0.0, 1.0, (t1 - 295) / 5, (t2 - 295) / 5,
                     (t_out - 285) / 10, now, 0.0, 10.0], dtype=np.float32)


def _frac(v):  # normalized [-1, 1] -> [0, 1]
    return (float(v) + 1.0) / 2.0


def _policy(**kw):
    kw.setdefault("alpha_ahu", 1.0)
    kw.setdefault("alpha_zone", 1.0)
    return A4Policy(_metadata(), SPEC, **kw)


class A4PolicyTest(unittest.TestCase):
    def test_cold_zone_keeps_ahu_running_even_if_average_in_band(self):
        # Average of 292 and 298.5 is 295.25: in band. PID would switch the AHU off.
        a = _policy().get_action(_obs(t1=292.0, t2=298.5))
        c, d = a["continuous_action"], a["discrete_action"]
        self.assertEqual(d[0], 1, "AHU must run while a zone is out of band")
        self.assertGreater(_frac(c[R1]), 0.5, "cold zone gets reheat")
        self.assertGreater(_frac(c[D2]), 0.5, "hot zone gets cooling air")
        self.assertEqual(_frac(c[R2]), 0.0)
        self.assertEqual(d[1], 1, "hot water on while a zone needs heat")

    def test_dual_max_reheat_first_then_airflow(self):
        small = _policy(ki=0.0).get_action(_obs(t1=294.0))["continuous_action"]  # 0.3 K below target
        self.assertGreater(_frac(small[R1]), 0.0)
        self.assertAlmostEqual(_frac(small[D1]), 0.1, places=5)  # still at minimum air
        big = _policy(ki=0.0).get_action(_obs(t1=290.0))["continuous_action"]
        self.assertEqual(_frac(big[R1]), 1.0)
        self.assertAlmostEqual(_frac(big[D1]), 0.5, places=5)  # heating maximum

    def test_all_zones_in_band_turns_ahu_off_after_hold(self):
        p = _policy(run_hold_steps=2)
        p.get_action(_obs(t1=292.0))
        outs = [p.get_action(_obs(t1=295.5, t2=295.5))["discrete_action"][0] for _ in range(4)]
        self.assertEqual(outs[-1], 0)
        self.assertEqual(outs[0], 1)

    def test_static_pressure_trim_and_respond(self):
        p = _policy(ki=0.0)
        low = p.get_action(_obs())["continuous_action"][1]
        self.assertAlmostEqual(float(low), 200.0 / 1000.0 - 1.0, places=5)  # 200 Pa floor
        for _ in range(3):
            high = p.get_action(_obs(t2=300.0))["continuous_action"][1]  # damper saturates
        self.assertGreater(float(high), float(low))

    def test_economizer_uses_cool_outside_air(self):
        a = _policy(ki=0.0).get_action(_obs(t2=298.5, t_out=283.0))["continuous_action"]
        self.assertLess(_frac(a[2]), 1.0)
        b = _policy(ki=0.0, economizer=False).get_action(_obs(t2=298.5, t_out=283.0))["continuous_action"]
        self.assertEqual(_frac(b[2]), 1.0)

    def test_cold_sat_when_outside_is_hotter(self):
        # Small cooling demand: reset would pick a warm SAT; with hot outside air
        # the rule picks the coldest SAT (least airflow to move the same heat).
        obs = _obs(t1=296.8, t2=296.8, t_out=310.0)
        reset = _policy(ki=0.0).get_action(obs)["continuous_action"][0]
        cold = _policy(ki=0.0, cold_sat_when_hot=True).get_action(obs)["continuous_action"][0]
        self.assertLess(float(cold), float(reset))
        self.assertAlmostEqual(float(cold), 2 * (286.0 - 285.0) / 20.0 - 1.0, places=5)
        cool_out = _policy(ki=0.0, cold_sat_when_hot=True).get_action(
            _obs(t1=296.8, t2=296.8, t_out=280.0))["continuous_action"][0]
        self.assertAlmostEqual(float(cool_out), float(reset), places=5)  # rule off

    def test_heat_respond_raises_pressure_for_saturated_heating(self):
        cold = _obs(t1=288.0, t2=288.0)
        plain = _policy(ki=0.0)
        resp = _policy(ki=0.0, heat_respond=True)
        for _ in range(3):
            p_plain = plain.get_action(cold)["continuous_action"][1]
            p_resp = resp.get_action(cold)["continuous_action"][1]
        self.assertAlmostEqual(float(p_plain), 200.0 / 1000.0 - 1.0, places=5)
        self.assertGreater(float(p_resp), float(p_plain))

    def test_setback_beyond_eco_window_when_uncapped(self):
        empty = _obs(now=0.0)
        empty[9] = 0.0  # nobody in
        capped = _policy(band_policy="occupancy", setback_k=8.0)
        free = _policy(band_policy="occupancy", setback_k=8.0, setback_eco_cap=False)
        self.assertEqual(capped._band(empty)[1], (289.3, 297.7))
        self.assertEqual(free._band(empty)[1], (286.3, 304.7))

    def test_deep_setback_guarded_by_outside_temperature(self):
        kw = dict(band_policy="occupancy", setback_k=8.0, setback_eco_cap=False,
                  setback_hi_max_k=298.0, deep_setback_min_out_k=263.15)
        mild, cold = _obs(now=0.0, t_out=280.0), _obs(now=0.0, t_out=250.0)
        mild[9] = cold[9] = 0.0
        self.assertEqual(_policy(**kw)._band(mild)[1], (286.3, 297.7))
        self.assertEqual(_policy(**kw)._band(cold)[1], (289.3, 297.7))

    def test_oat_fix_reads_raw_kelvin(self):
        o = _obs()
        o[6] = 280.0  # raw kelvin, as the simulator emits it
        self.assertAlmostEqual(_policy(oat_fix=True)._outside_temp(o, 6), 280.0)
        self.assertGreater(_policy()._outside_temp(o, 6), 1000.0)  # legacy A5 behaviour
        o[6] = -0.5  # still normalised -> de-normalise
        self.assertAlmostEqual(_policy(oat_fix=True)._outside_temp(o, 6), 280.0)

    def test_optimal_start_recovers_just_in_time(self):
        def at(hour, t):
            o = _obs(t1=t, t2=t, now=0.0)
            o[9] = 0.0
            o[0], o[1] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
            return o
        kw = dict(band_policy="occupancy", setback_k=8.0, setback_eco_cap=False,
                  optimal_start=True, os_rate_init=2.0, os_margin_h=0.25)
        # 287 K -> target 294.3 K needs 7.3 K / 2 K/h + 0.25 h = 3.9 h before 06:00
        self.assertEqual(_policy(**kw)._band(at(1.0, 287.0))[0], "SETBACK")
        self.assertEqual(_policy(**kw)._band(at(2.5, 287.0))[0], "COMFORT")
        # a warm building stays in setback until much later
        self.assertEqual(_policy(**kw)._band(at(5.0, 294.0))[0], "SETBACK")

    def test_optimal_start_cools_hot_building_in_time(self):
        def at(hour, t):
            o = _obs(t1=t, t2=t, now=0.0)
            o[9] = 0.0
            o[0], o[1] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
            return o
        kw = dict(band_policy="occupancy", setback_k=8.0, setback_eco_cap=False,
                  optimal_start=True, os_margin_h=0.25, os_cool_rate_init=1.0)
        # 302 K -> 296.7 K target needs 5.3 h at 1 K/h (+0.25 h) before 06:00
        self.assertEqual(_policy(**kw, os_cool=True)._band(at(0.5, 302.0))[0], "COMFORT")
        self.assertEqual(_policy(**kw, os_cool=True)._band(at(23.0, 302.0))[0], "SETBACK")
        self.assertEqual(_policy(**kw)._band(at(0.5, 302.0))[0], "SETBACK")  # heating-only OS

    def test_optimal_start_skips_weekend_mornings(self):
        def at(day, hour, t):
            o = _obs(t1=t, t2=t, now=0.0)
            o[9] = 0.0
            o[0], o[1] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
            o[2], o[3] = np.sin(2 * np.pi * day / 7), np.cos(2 * np.pi * day / 7)
            return o
        kw = dict(band_policy="occupancy", setback_k=8.0, setback_eco_cap=False,
                  optimal_start=True, os_rate_init=1.0, os_skip_weekend=True)
        self.assertEqual(_policy(**kw)._band(at(4, 23.0, 287.0))[0], "SETBACK")  # Fri night -> Sat
        self.assertEqual(_policy(**kw)._band(at(5, 3.0, 287.0))[0], "SETBACK")   # Sat early
        self.assertEqual(_policy(**kw)._band(at(6, 23.0, 287.0))[0], "COMFORT")  # Sun night -> Mon
        self.assertEqual(_policy(**kw)._band(at(0, 3.0, 287.0))[0], "COMFORT")   # Mon early

    def test_optimal_start_learns_warm_up_rate(self):
        p = _policy(band_policy="occupancy", setback_k=8.0, setback_eco_cap=False,
                    optimal_start=True, os_rate_init=2.0)
        for k in range(12):  # 1 h of recovery at 1 K/h, 5-minute steps
            h, t = 4.0 + k / 12, 288.0 + k / 12
            o = _obs(t1=t, t2=t, now=0.0)
            o[9] = 0.0
            o[0], o[1] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
            p._band(o)
        self.assertLess(p.os_rate, 2.0)

    def test_precondition_restores_comfort_before_morning(self):
        def at(hour):
            o = _obs(now=0.0)
            o[9] = 0.0
            o[0], o[1] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
            return o
        p = _policy(band_policy="occupancy", setback_k=3.0, precondition_h=2.0)  # morning 6 h
        self.assertEqual(p._band(at(4.5))[0], "COMFORT")
        self.assertEqual(p._band(at(2.0))[0], "SETBACK")

    def test_boiler_off_without_heat_demand(self):
        hot = _obs(t1=298.5, t2=298.5)  # cooling only: AHU runs, no zone heats
        self.assertEqual(_policy().get_action(hot)["discrete_action"][1], 1)
        self.assertEqual(_policy(boiler_follows_ahu=False).get_action(hot)["discrete_action"][1], 0)

    def test_water_reset_scales_with_heat_demand(self):
        small = _policy(ki=0.0, water_reset_min_k=330.0).get_action(_obs(t1=294.2))["continuous_action"][4]
        big = _policy(ki=0.0, water_reset_min_k=330.0).get_action(_obs(t1=288.0))["continuous_action"][4]
        self.assertLess(float(small), float(big))
        self.assertAlmostEqual(float(big), 1.0, places=5)  # full demand -> 350 K

    def test_action_contract_for_all_variants(self):
        rng = np.random.default_rng(0)
        for name, kw in A4_VARIANTS.items():
            p = A4Policy(_metadata(), SPEC, **kw)
            for _ in range(20):
                a = p.get_action(_obs(*rng.uniform(285, 305, 2), t_out=rng.uniform(240, 315),
                                      now=float(rng.integers(0, 2))))
                c, d = a["continuous_action"], a["discrete_action"]
                self.assertEqual(c.shape, (9,), name)
                self.assertEqual(c.dtype, np.float32)
                self.assertTrue(np.all(np.abs(c) <= 1.0), name)
                self.assertTrue(set(np.unique(d)) <= {0, 1}, name)


if __name__ == "__main__":
    unittest.main()
