"""A4: zone-level, physics-informed controller (ASHRAE Guideline 36 style).

Why, from the simulator code and our measurements:

* An air handler that is OFF has zero static pressure, so every VAV on it gets
  (almost) zero airflow, and VAV reheat heat is proportional to airflow
  (``vav.py``: ``compute_reheat_energy_rate``). The PID/A1 family turns an AHU
  off whenever the AVERAGE of its zones is in band, which starves the zones that
  are not: on denver_8, 73 % of the occupied cold zone-steps under A1 had their
  AHU off.
* Reheat heat is bounded by ``flow * (35 C discharge cap - supply air temp)``,
  so a zone that is far below its band needs MORE air, not the 10 % floor:
  dual-maximum sequencing (reheat valve first at minimum air, then airflow).
* The air handler can only cool (``get_supply_air_temp`` = min(mixed air,
  setpoint)); all heating is VAV reheat from the hot-water loop. Recirculation
  is capped at 70 %, so at least 30 % of the air is outside air.
* Fan power = flow * static pressure / efficiency and the pressure floor while
  running is 200 Pa, so static pressure is trimmed down to the floor and only
  raised when zone dampers saturate (trim & respond).

Per zone: a PI loop on each band edge yields a heating and a cooling demand in
[0, 1]; demands map to damper/reheat by dual-max. Per AHU: run while any of its
zones has demand (plus a hold), supply-air temperature reset from the largest
cooling demand, economizer when outside air is cooler than the return air,
static pressure by trim & respond. Hot water: on with high temperature while any
zone needs heat. Every threshold is a constructor argument so it can be
ablated (``A4_VARIANTS``, ``scripts/run_ablation.py`` spec ``a4:NAME``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from smart_buildings.baselines.pid import PIDPolicy

_DEFAULT_RANGES = {
    "supply_air_static_pressure_setpoint": (0.0, 2000.0),
    "supply_air_temperature_setpoint": (285.0, 305.0),
    "supply_water_temperature_setpoint": (310.0, 350.0),
    "differential_pressure_setpoint": (0.0, 20.0),
}


class A4Policy:
    """Zone-level dual-max controller with AHU trim & respond."""

    name = "a4"

    def __init__(
        self,
        building_meta_data,
        action_spec,
        band_policy: str = "comfort_always",
        comfort_margin_k: float = 0.3,
        setback_k: float = 2.0,
        kp: float = 0.6,
        ki: float = 0.05,
        heat_reheat_share: float = 0.5,
        heat_damper_max: float = 0.5,
        damper_min: float = 0.1,
        run_hold_steps: int = 3,
        pressure_min_pa: float = 200.0,
        pressure_max_pa: float = 1200.0,
        pressure_up_pa: float = 100.0,
        pressure_down_pa: float = 25.0,
        saturated_damper: float = 0.95,
        sat_cool_high_k: float = 291.0,
        sat_cool_low_k: float = 286.0,
        sat_idle_k: float = 305.0,
        economizer: bool = True,
        water_heat_k: float = 350.0,
        water_idle_k: float = 310.0,
        water_dp_heat: float = 1.0,
        alpha_ahu: float = 0.5,
        alpha_zone: float = 1.0,
        cold_sat_when_hot: bool = False,
        cold_sat_margin_k: float = 0.0,
        cold_sat_needs_no_heat: bool = False,
        heat_respond: bool = False,
        setback_eco_cap: bool = True,
        precondition_h: float = 0.0,
        boiler_follows_ahu: bool = True,
        water_reset_min_k: float | None = None,
        cold_sat_comfort_only: bool = False,
        setback_hi_max_k: float | None = None,
        deep_setback_min_out_k: float | None = None,
        oat_fix: bool = False,
        optimal_start: bool = False,
        os_rate_init: float = 1.5,
        os_margin_h: float = 0.25,
        os_cool: bool = False,
        os_cool_rate_init: float = 1.0,
        os_skip_weekend: bool = False,
        water_reset_min_out_k: float | None = None,
        heat_respond_max_out_k: float | None = None,
    ) -> None:
        if band_policy not in {"comfort_always", "schedule", "occupancy"}:
            raise ValueError(f"unknown band_policy {band_policy!r}")
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.map = PIDPolicy(building_meta_data, action_spec)  # index mapping + helpers
        self.band_policy = band_policy
        self.margin = float(comfort_margin_k)
        self.setback_k = float(setback_k)
        self.kp, self.ki = float(kp), float(ki)
        self.heat_reheat_share = float(np.clip(heat_reheat_share, 0.05, 1.0))
        self.heat_damper_max = float(heat_damper_max)
        self.damper_min = float(damper_min)
        self.run_hold_steps = int(run_hold_steps)
        self.p_min, self.p_max = float(pressure_min_pa), float(pressure_max_pa)
        self.p_up, self.p_down = float(pressure_up_pa), float(pressure_down_pa)
        self.saturated_damper = float(saturated_damper)
        self.sat_cool_high, self.sat_cool_low = float(sat_cool_high_k), float(sat_cool_low_k)
        self.sat_idle = float(sat_idle_k)
        self.economizer = bool(economizer)
        self.water_heat, self.water_idle = float(water_heat_k), float(water_idle_k)
        self.water_dp_heat = float(np.clip(water_dp_heat, 0.0, 1.0))
        self.alpha_ahu = float(np.clip(alpha_ahu, 0.0, 1.0))
        self.alpha_zone = float(np.clip(alpha_zone, 0.0, 1.0))
        # Outside air (>= 30 %) must be cooled with every m3 supplied, so when it
        # is hotter than the return air the coldest supply air (least flow) wins.
        self.cold_sat_when_hot = bool(cold_sat_when_hot)
        # Guards: outside must be this much hotter than return air, and (if set)
        # no zone on the AHU may be heating (its minimum air would be overcooled).
        self.cold_sat_margin = float(cold_sat_margin_k)
        self.cold_sat_needs_no_heat = bool(cold_sat_needs_no_heat)
        # A heating zone never reaches the cooling damper threshold; let a fully
        # saturated heating demand raise static pressure too (else flow is capped).
        self.heat_respond = bool(heat_respond)
        # A6: productivity regret only counts occupied steps, so while empty the
        # band need not stop at the eco window; precondition_h starts recovery
        # that many hours before morning_start_hour (comfort_mode_soon is 1 h).
        self.setback_eco_cap = bool(setback_eco_cap)
        self.precondition_h = float(precondition_h)
        # Optional ceiling for the setback cooling edge (deep heating-side setback only).
        self.setback_hi_max = None if setback_hi_max_k is None else float(setback_hi_max_k)
        # Below this outside temperature the heating edge stays at the eco window:
        # in deep cold a deep setback cannot recover before occupancy (fairbanks_1).
        # The outside-air temperature observation is raw kelvin (zone temperatures
        # are normalised). A4/A5 de-normalised it again (~3000 K), so the
        # economizer never engaged and "outside hotter" was always true.
        self.oat_fix = bool(oat_fix)
        # Optimal start: leave setback just early enough that the coldest zone
        # reaches the comfort band by morning_start_hour. The warm-up rate (K/h)
        # is learned online from recovery periods of the same building.
        self.optimal_start = bool(optimal_start)
        self.os_rate = float(os_rate_init)
        self.os_margin_h = float(os_margin_h)
        self._os_prev: tuple[float, float] | None = None  # (hour, coldest zone K) while recovering
        # Same for the cooling side: pull-down rate of the hottest zone (K/h).
        self.os_cool = bool(os_cool)
        # Mon=0..Sun=6 from dow features (verified: comfort only on days 0-4).
        self.os_skip_weekend = bool(os_skip_weekend)
        # Cold-climate guards: demand-based hot water only when outside is at
        # least this warm; heat_respond only when outside is colder than this.
        self.water_reset_min_out = None if water_reset_min_out_k is None else float(water_reset_min_out_k)
        self.heat_respond_max_out = None if heat_respond_max_out_k is None else float(heat_respond_max_out_k)
        self.os_cool_rate = float(os_cool_rate_init)
        self._os_cool_prev: tuple[float, float] | None = None
        self.deep_min_out = None if deep_setback_min_out_k is None else float(deep_setback_min_out_k)
        self.morning_h = float(building_meta_data.get("morning_start_hour", 6))
        # Boiler on only for heating demand (A5 also runs it whenever an AHU runs).
        self.boiler_follows_ahu = bool(boiler_follows_ahu)
        # Hot-water setpoint scaled with the largest heating demand (tank loss).
        self.water_reset_min = None if water_reset_min_k is None else float(water_reset_min_k)
        self.cold_sat_comfort_only = bool(cold_sat_comfort_only)

        self.comfort = tuple(map(float, building_meta_data["comfort_temp_window"]))
        self.eco = tuple(map(float, building_meta_data["eco_temp_window"]))
        self.n_cont = int(building_meta_data["n_continuous_action"])
        self.n_disc = int(building_meta_data["n_discrete_action"])

        fields = list(building_meta_data["observation_field_names"])
        index = {n: i for i, n in enumerate(fields)}
        self.now_idx = index.get("comfort_mode_now")
        self.soon_idx = index.get("comfort_mode_soon")
        self.occ_idx = index.get("num_occupants")  # raw head count
        self.hod_idx = (index.get("hod_sin_000"), index.get("hod_cos_000"))
        self.dow_idx = (index.get("dow_sin_000"), index.get("dow_cos_000"))
        norm = building_meta_data.get("observation_normalization_metadata", {})
        oat = norm.get("outside_air_temperature_sensor")
        self.oat_norm = (oat["sample_mean"], oat["sample_std"]) if oat else None
        anorm = building_meta_data.get("action_normalization_metadata", {})

        self.ahus = []
        for i, ctrl in enumerate(self.map.ahu_controllers):
            ahu_id = ctrl["ahu_id"]
            self.ahus.append({
                "zones": [(o, a.get("supply_air_damper_percentage_command"),
                           a.get("reheat_valve_percentage_command")) for _, o, a in ctrl["zones"]],
                "temp_idx": ctrl["temp_idx"],
                "pressure_idx": ctrl["pressure_idx"],
                "recirc_idx": self.map.recirculation_indices[i]
                if i < len(self.map.recirculation_indices) else None,
                "run_idx": ctrl["run_discrete_idx"],
                "oat_idx": index.get(f"ahs_{ahu_id}_outside_air_temperature_sensor"),
                "p_range": self._range(anorm, f"{ahu_id}_supply_air_static_pressure_setpoint"),
                "t_range": self._range(anorm, f"{ahu_id}_supply_air_temperature_setpoint"),
            })
        self.water_range = self._range(anorm, "supply_water_temperature_setpoint")
        self.dp_range = self._range(anorm, "differential_pressure_setpoint")

        n_zones = sum(len(a["zones"]) for a in self.ahus)
        self.i_heat = np.zeros(n_zones)
        self.i_cool = np.zeros(n_zones)
        self.pressure = [self.p_min] * len(self.ahus)
        self.hold = [0] * len(self.ahus)
        self.water_hold = 0
        self._zone_mask = np.zeros(self.n_cont, dtype=bool)
        for a in self.ahus:
            for _, d, r in a["zones"]:
                for idx in (d, r):
                    if idx is not None and 0 <= idx < self.n_cont:
                        self._zone_mask[idx] = True
        self._last: np.ndarray | None = None
        self._mode_counts: dict[str, int] = {}

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _range(anorm: dict, key: str) -> tuple[float, float]:
        if key in anorm:
            return anorm[key]["min_native_value"], anorm[key]["max_native_value"]
        for suffix, rng in _DEFAULT_RANGES.items():
            if key.endswith(suffix):
                return rng
        raise KeyError(key)

    @staticmethod
    def _norm(value: float, rng: tuple[float, float]) -> float:
        lo, hi = rng
        return float(np.clip(2.0 * (value - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    def _flag(self, obs, idx) -> bool:
        return idx is not None and float(obs[idx]) >= 0.5

    def _band(self, obs) -> tuple[str, tuple[float, float]]:
        lo, hi = self.comfort
        setback = False
        if self.band_policy != "comfort_always":
            setback = not (self._flag(obs, self.now_idx) or self._flag(obs, self.soon_idx))
            # "occupancy": people outside the schedule still get the comfort band
            # (productivity regret only counts occupied steps).
            occupied = self.occ_idx is not None and float(obs[self.occ_idx]) > 0.005
            if self.band_policy == "occupancy" and occupied:
                setback = False
        if self.optimal_start:
            setback = self._optimal_start(obs, setback, lo, hi)
        if setback and self.precondition_h > 0:
            hour = self._hour(obs)
            if hour is not None and (self.morning_h - hour) % 24.0 <= self.precondition_h:
                setback = False
        if setback:
            lo, hi = lo - self.setback_k, hi + self.setback_k
            too_cold = False
            if self.deep_min_out is not None and self.ahus:
                t_out = self._outside_temp(obs, self.ahus[0]["oat_idx"])
                too_cold = t_out is not None and t_out < self.deep_min_out
            if self.setback_eco_cap or too_cold:
                lo, hi = max(self.eco[0], lo), min(self.eco[1], hi)
            if self.setback_hi_max is not None:
                hi = min(self.setback_hi_max, hi)
            mode = "SETBACK"
        else:
            mode = "COMFORT"
        if hi - lo > 2 * self.margin:
            return mode, (lo + self.margin, hi - self.margin)
        mid = 0.5 * (lo + hi)
        return mode, (mid, mid)

    def _coldest_zone(self, obs) -> float | None:
        temps = [self.map._denormalize_zone_temp(float(obs[o])) for a in self.ahus for o, _, _ in a["zones"]]
        return min(temps) if temps else None

    def _hottest_zone(self, obs) -> float | None:
        temps = [self.map._denormalize_zone_temp(float(obs[o])) for a in self.ahus for o, _, _ in a["zones"]]
        return max(temps) if temps else None

    def _optimal_start(self, obs, setback: bool, comfort_lo: float, comfort_hi: float) -> bool:
        hour, t_min = self._hour(obs), self._coldest_zone(obs)
        if hour is None or t_min is None:
            return setback
        cool_need_h = self._cool_need_h(obs, hour, setback, comfort_hi) if self.os_cool else 0.0
        target = comfort_lo + self.margin
        # Learn the warm-up rate while recovering (not in setback) below the band.
        if self._os_prev is not None:
            h0, t0 = self._os_prev
            dt = (hour - h0) % 24.0
            if 0.0 < dt < 0.5:
                rate = (t_min - t0) / dt
                self.os_rate = float(np.clip(0.9 * self.os_rate + 0.1 * rate, 0.3, 6.0))
        self._os_prev = None
        if not setback:
            if t_min < target - 0.2:
                self._os_prev = (hour, t_min)
            return setback
        need_h = max(max(0.0, target - t_min) / self.os_rate, cool_need_h) + self.os_margin_h
        if self.os_skip_weekend and not self._workday_ahead(obs, hour):
            return True  # next morning is a weekend: no recovery needed
        if (self.morning_h - hour) % 24.0 <= need_h:
            if t_min < target - 0.2:
                self._os_prev = (hour, t_min)
            return False  # start recovery now
        return True

    def _cool_need_h(self, obs, hour: float, setback: bool, comfort_hi: float) -> float:
        """Hours needed to pull the hottest zone into the band; learns the rate."""
        t_max = self._hottest_zone(obs)
        if t_max is None:
            return 0.0
        target = comfort_hi - self.margin
        if self._os_cool_prev is not None:
            h0, t0 = self._os_cool_prev
            dt = (hour - h0) % 24.0
            if 0.0 < dt < 0.5:
                rate = (t0 - t_max) / dt
                self.os_cool_rate = float(np.clip(0.9 * self.os_cool_rate + 0.1 * rate, 0.3, 6.0))
        self._os_cool_prev = None
        need = max(0.0, t_max - target) / self.os_cool_rate
        recovering = (not setback) or (self.morning_h - hour) % 24.0 <= need + self.os_margin_h
        if recovering and t_max > target + 0.2:
            self._os_cool_prev = (hour, t_max)
        return need

    def _workday_ahead(self, obs, hour: float) -> bool:
        s_idx, c_idx = self.dow_idx
        if s_idx is None or c_idx is None:
            return True
        rad = float(np.arctan2(float(obs[s_idx]), float(obs[c_idx]))) % (2.0 * np.pi)
        day = int(round(rad * 7.0 / (2.0 * np.pi))) % 7
        if hour >= self.morning_h:
            day = (day + 1) % 7
        return day < 5

    def _hour(self, obs) -> float | None:
        s_idx, c_idx = self.hod_idx
        if s_idx is None or c_idx is None:
            return None
        rad = float(np.arctan2(float(obs[s_idx]), float(obs[c_idx]))) % (2.0 * np.pi)
        return rad * 24.0 / (2.0 * np.pi)

    def _outside_temp(self, obs, oat_idx) -> float | None:
        if oat_idx is None or self.oat_norm is None:
            return None
        value = float(obs[oat_idx])
        if self.oat_fix and value > 150.0:  # already kelvin
            return value
        mean, std = self.oat_norm
        return value * std + mean

    # ------------------------------------------------------------------ action
    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        mode, (lo_t, hi_t) = self._band(obs)
        self._mode_counts[mode] = self._mode_counts.get(mode, 0) + 1

        cont = np.zeros(self.n_cont, dtype=np.float64)
        disc = np.zeros(self.n_disc, dtype=np.int32)
        any_heat = False
        any_run = False
        heat_all = 0.0
        z = 0
        for i, ahu in enumerate(self.ahus):
            max_cool = 0.0
            max_heat = 0.0
            saturated = 0
            temps = []
            t_out_ahu = self._outside_temp(obs, ahu["oat_idx"])
            heat_respond = self.heat_respond
            if self.heat_respond_max_out is not None:
                heat_respond = t_out_ahu is not None and t_out_ahu < self.heat_respond_max_out
            for obs_idx, d_idx, r_idx in ahu["zones"]:
                t = self.map._denormalize_zone_temp(float(obs[obs_idx]))
                temps.append(t)
                heat_err, cool_err = lo_t - t, t - hi_t
                self.i_heat[z] = float(np.clip(self.i_heat[z] + self.ki * heat_err, 0.0, 1.0))
                self.i_cool[z] = float(np.clip(self.i_cool[z] + self.ki * cool_err, 0.0, 1.0))
                heat = float(np.clip(self.kp * heat_err + self.i_heat[z], 0.0, 1.0))
                cool = float(np.clip(self.kp * cool_err + self.i_cool[z], 0.0, 1.0))
                if heat > 0 and cool > 0:  # cannot both hold; keep the larger
                    heat, cool = (heat, 0.0) if heat >= cool else (0.0, cool)

                if heat > 0:
                    reheat = min(1.0, heat / self.heat_reheat_share)
                    extra = max(0.0, (heat - self.heat_reheat_share) / (1.0 - self.heat_reheat_share + 1e-9))
                    damper = self.damper_min + min(1.0, extra) * (self.heat_damper_max - self.damper_min)
                else:
                    reheat = 0.0
                    damper = self.damper_min + cool * (1.0 - self.damper_min)
                if d_idx is not None:
                    cont[d_idx] = 2.0 * damper - 1.0
                if r_idx is not None:
                    cont[r_idx] = 2.0 * reheat - 1.0
                saturated += damper >= self.saturated_damper or (heat_respond and heat >= 0.99)
                max_cool = max(max_cool, cool)
                max_heat = max(max_heat, heat)
                z += 1

            demand = max_cool > 0 or max_heat > 0
            self.hold[i] = self.run_hold_steps if demand else max(0, self.hold[i] - 1)
            run = demand or self.hold[i] > 0
            disc[ahu["run_idx"]] = int(run)
            any_run |= run
            any_heat |= max_heat > 0
            heat_all = max(heat_all, max_heat)

            # Static pressure: trim & respond on saturated dampers.
            if saturated:
                self.pressure[i] = min(self.p_max, self.pressure[i] + self.p_up * saturated)
            else:
                self.pressure[i] = max(self.p_min, self.pressure[i] - self.p_down)
            if ahu["pressure_idx"] is not None:
                cont[ahu["pressure_idx"]] = self._norm(self.pressure[i], ahu["p_range"])

            # Supply-air temperature reset: cool only as hard as the worst zone needs.
            t_out = self._outside_temp(obs, ahu["oat_idx"])
            t_ret = float(np.mean(temps)) if temps else None
            if max_cool > 0:
                sat = self.sat_cool_high - max_cool * (self.sat_cool_high - self.sat_cool_low)
                hot_outside = (t_out is not None and t_ret is not None
                               and t_out >= t_ret + self.cold_sat_margin)
                heating_here = self.cold_sat_needs_no_heat and max_heat > 0
                setback_now = self.cold_sat_comfort_only and mode == "SETBACK"
                if self.cold_sat_when_hot and hot_outside and not heating_here and not setback_now:
                    sat = self.sat_cool_low
            else:
                sat = self.sat_idle
            cont[ahu["temp_idx"]] = self._norm(sat, ahu["t_range"])

            # Economizer: mix outside air down toward the SAT target when it is cooler.
            if ahu["recirc_idx"] is not None:
                recirc = 1.0
                if self.economizer and max_cool > 0 and t_out is not None and t_ret is not None:
                    if t_out < t_ret - 0.5:
                        recirc = float(np.clip((sat - t_out) / (t_ret - t_out), 0.0, 1.0))
                cont[ahu["recirc_idx"]] = 2.0 * recirc - 1.0

        # Hot water loop.
        self.water_hold = self.run_hold_steps if any_heat else max(0, self.water_hold - 1)
        water_on = any_heat or self.water_hold > 0
        if self.map.water_temp_idx is not None:
            water_t = self.water_heat if water_on else self.water_idle
            reset_ok = True
            if self.water_reset_min_out is not None and self.ahus:
                t_o = self._outside_temp(obs, self.ahus[0]["oat_idx"])
                reset_ok = t_o is not None and t_o >= self.water_reset_min_out
            if water_on and self.water_reset_min is not None and reset_ok:
                water_t = self.water_reset_min + heat_all * (self.water_heat - self.water_reset_min)
            cont[self.map.water_temp_idx] = self._norm(water_t, self.water_range)
        if self.map.water_pressure_idx is not None:
            dp = self.dp_range[0] + (self.dp_range[1] - self.dp_range[0]) * (self.water_dp_heat if water_on else 0.0)
            cont[self.map.water_pressure_idx] = self._norm(dp, self.dp_range)
        if 0 <= self.map.water_discrete_idx < self.n_disc:
            disc[self.map.water_discrete_idx] = int(water_on or (self.boiler_follows_ahu and any_run))

        out = self._smooth(cont)
        self._validate(out, disc)
        return {"continuous_action": out, "discrete_action": disc}

    def _smooth(self, cont: np.ndarray) -> np.ndarray:
        if self._last is not None:
            alpha = np.where(self._zone_mask, self.alpha_zone, self.alpha_ahu)
            cont = (1.0 - alpha) * self._last + alpha * cont
        out = np.clip(cont, -1.0, 1.0).astype(np.float32)
        self._last = out.astype(np.float64)
        return out

    def _validate(self, cont: np.ndarray, disc: np.ndarray) -> None:
        c_shape = tuple(getattr(self.action_spec["continuous_action"], "shape", cont.shape))
        d_shape = tuple(getattr(self.action_spec["discrete_action"], "shape", disc.shape))
        if cont.shape != c_shape or disc.shape != d_shape:
            raise ValueError(f"A4 action shape {cont.shape}/{disc.shape}, expected {c_shape}/{d_shape}")
        if not np.all(np.isfinite(cont)):
            raise ValueError("A4 produced non-finite continuous action")
        if np.any((disc != 0) & (disc != 1)):
            raise ValueError("A4 produced invalid discrete action")

    def stats(self) -> dict[str, int]:
        return dict(self._mode_counts)


# Named ablation variants used by scripts/run_ablation.py ("a4:NAME").
A4_VARIANTS: dict[str, dict[str, Any]] = {
    "default": {},
    "smooth": dict(alpha_ahu=1 / 6, alpha_zone=1 / 3),
    "no_smooth": dict(alpha_ahu=1.0, alpha_zone=1.0),
    "setback": dict(band_policy="schedule", setback_k=2.0),
    "heatmax70": dict(heat_damper_max=0.7),
    "water330": dict(water_heat_k=330.0),
    "no_econ": dict(economizer=False),
    "margin05": dict(comfort_margin_k=0.5),
}
# A5 round: energy/carbon on top of "smooth" (its productivity regret is ~0).
_SMOOTH = A4_VARIANTS["smooth"]
A4_VARIANTS.update({
    "s_sb1": dict(_SMOOTH, band_policy="occupancy", setback_k=1.0),
    "s_sb2": dict(_SMOOTH, band_policy="occupancy", setback_k=2.0),
    "s_sb3": dict(_SMOOTH, band_policy="occupancy", setback_k=3.0),
    "s_margin01": dict(_SMOOTH, comfort_margin_k=0.1),
    "s_dmin05": dict(_SMOOTH, damper_min=0.05),
    "s_water330": dict(_SMOOTH, water_heat_k=330.0),
    "s_combo": dict(_SMOOTH, band_policy="occupancy", setback_k=2.0,
                    comfort_margin_k=0.1, damper_min=0.05),
    # setback down to the eco window edge (setback_k is clipped by it)
    "s_sb5": dict(_SMOOTH, band_policy="occupancy", setback_k=5.0),
    "s_sb3_dmin05": dict(_SMOOTH, band_policy="occupancy", setback_k=3.0, damper_min=0.05),
    "s_sb3_w330": dict(_SMOOTH, band_policy="occupancy", setback_k=3.0, water_heat_k=330.0),
})
# A5 submission: smooth + 3 K setback while unscheduled and empty.
# dev10 1-week: 0.01610 vs smooth 0.0178, better or equal on 10/10 scenarios
# (results/ablation/a5_dev10_week*.log). s_sb5 0.01605 / s_sb3_w330 0.01607 tie
# but s_sb5 raises productivity regret in the coldest scenario.
A4_VARIANTS["a5"] = dict(A4_VARIANTS["s_sb3"])

# A6 round: rules from the A5 device diagnosis (scripts/diagnose_a5.py).
_A5 = A4_VARIANTS["a5"]
A4_VARIANTS.update({
    "a5_coldsat": dict(_A5, cold_sat_when_hot=True),
    "a5_heatresp": dict(_A5, heat_respond=True),
    "a5_both": dict(_A5, cold_sat_when_hot=True, heat_respond=True),
    "a5_both_hm70": dict(_A5, cold_sat_when_hot=True, heat_respond=True, heat_damper_max=0.7),
    "a5_cs_noheat": dict(_A5, cold_sat_when_hot=True, cold_sat_needs_no_heat=True),
    "a5_cs_m3": dict(_A5, cold_sat_when_hot=True, cold_sat_margin_k=3.0),
    "a5_cs_noheat_m3": dict(_A5, cold_sat_when_hot=True, cold_sat_needs_no_heat=True,
                            cold_sat_margin_k=3.0),
})

# A6 screening (after A5 Kaggle 0.01489, -44% vs A4): A5 still loses ~43% of
# its dev10 score while the building is empty (gas 0.0046, cooling 0.0018), and
# the eco-window cap leaves only +1 K of setback on the cooling side.
A4_VARIANTS.update({
    "a6_sb5x": dict(_A5, setback_k=5.0, setback_eco_cap=False),
    "a6_sb8x": dict(_A5, setback_k=8.0, setback_eco_cap=False),
    "a6_sb8x_pre2": dict(_A5, setback_k=8.0, setback_eco_cap=False, precondition_h=2.0),
    "a6_boiler": dict(_A5, boiler_follows_ahu=False),
    "a6_wreset": dict(_A5, water_reset_min_k=330.0),
    "a6_cs_comfort": dict(_A5, cold_sat_when_hot=True, cold_sat_needs_no_heat=True,
                          cold_sat_comfort_only=True),
    "a6_p150": dict(_A5, pressure_min_pa=150.0),
    "a6_all": dict(_A5, setback_k=8.0, setback_eco_cap=False, precondition_h=2.0,
                   boiler_follows_ahu=False, water_reset_min_k=330.0),
    "a6_mid": dict(_A5, setback_k=5.0, setback_eco_cap=False, precondition_h=2.0,
                   boiler_follows_ahu=False, water_reset_min_k=330.0),
})
# A6 fast check (results/ablation/a6_fast12.log): a6_mid 0.01477 and a6_all
# 0.01496 vs A5 0.01368 on the 12 scenarios; worse on hot climates (phoenix_5
# +45 %, singapore_4 +35 %, morning productivity regret). Split the parts:
A4_VARIANTS.update({
    "a6_pre2": dict(_A5, precondition_h=2.0),
    "a6_lo8x": dict(_A5, setback_k=8.0, setback_eco_cap=False, setback_hi_max_k=298.0),
})
# Parts (results/ablation/a6_parts12.log, 12 scenarios, A5 0.01368):
# boiler 0.01368 (no effect), wreset 0.01366 (never worse), pre2 0.01405 (worse
# on 7/12), lo8x 0.01396 (better on 7/12, up to -30 %, but fairbanks_1 +12 %:
# morning regret after a deep setback at -26 C). Guard the deep setback by
# outside temperature:
_LO8 = dict(_A5, setback_k=8.0, setback_eco_cap=False, setback_hi_max_k=298.0)
A4_VARIANTS.update({
    "a6b_lo8_t263": dict(_LO8, deep_setback_min_out_k=263.15),
    "a6b_lo8_t273": dict(_LO8, deep_setback_min_out_k=273.15),
    "a6b_lo8_t263_wr": dict(_LO8, deep_setback_min_out_k=263.15, water_reset_min_k=330.0),
})
# OAT bug found (see oat_fix): the guard above never fired. Re-test with the fix;
# the economizer now engages for the first time.
_FIX = dict(_A5, oat_fix=True)
A4_VARIANTS.update({
    "a6c_econ": dict(_FIX),
    "a6c_lo8_t263": dict(_FIX, setback_k=8.0, setback_eco_cap=False, setback_hi_max_k=298.0,
                         deep_setback_min_out_k=263.15),
    "a6c_lo8_t263_wr": dict(_FIX, setback_k=8.0, setback_eco_cap=False, setback_hi_max_k=298.0,
                            deep_setback_min_out_k=263.15, water_reset_min_k=330.0),
    "a6c_lo8_t273_wr": dict(_FIX, setback_k=8.0, setback_eco_cap=False, setback_hi_max_k=298.0,
                            deep_setback_min_out_k=273.15, water_reset_min_k=330.0),
})
# Optimal start (A3_A4_A5_INSIGHTS.md 6.3/6.4): deep heating-side setback with
# just-in-time recovery instead of a fixed pre-conditioning window.
_OS = dict(_FIX, setback_k=8.0, setback_eco_cap=False, setback_hi_max_k=298.0,
           optimal_start=True, water_reset_min_k=330.0)
A4_VARIANTS.update({
    "a6d_os": dict(_OS),
    "a6d_os_m05": dict(_OS, os_margin_h=0.5),
    "a6d_os5": dict(_OS, setback_k=5.0),
})
# A6 submission (built before the screening finished, at the user's request):
# the safer of the two combined candidates (5 K uncapped setback, not 8 K).
# Replaced: a6_mid was worse than A5 (12 scenarios 0.01477 vs 0.01368; was
# submitted as "A5 v2"). Now a6 = A5 + oat_fix (economizer finally works):
# 12 scenarios 0.01344 vs 0.01368, never worse, up to -27 % (a6c_fix12.log).
A4_VARIANTS["a6"] = dict(A4_VARIANTS["a6c_econ"])
# A6b submission: oat_fix + 8 K heating-side setback (cooling edge 298 K) with
# optimal start + demand-based hot water. 12 scenarios 0.01320 vs A5 0.01368
# (-3.5 %), no scenario worse than A5 by > 2 %; fairbanks_1 0.07245 vs 0.07315
# (results/ablation/a6d_os12.log).
A4_VARIANTS["a6b"] = dict(A4_VARIANTS["a6d_os"])

# A7 round: the cooling edge of the empty-building band too, with symmetric
# optimal start (learned pull-down rate). A6b kept it at 298 K because without
# timed recovery a 302 K night left hot climates unable to cool down by morning.
_A6B = A4_VARIANTS["a6b"]
A4_VARIANTS.update({
    "a7_osc_298": dict(_A6B, os_cool=True),                         # isolates the rate logic
    "a7_osc_302": dict(_A6B, os_cool=True, setback_hi_max_k=302.0),
    "a7_osc_305": dict(_A6B, os_cool=True, setback_hi_max_k=None),  # comfort hi + 8 K
})

# A8 round (A3_A4_A5_INSIGHTS.md 6.7): rules on top of a6b, each alone first.
# C1 (lower minimum airflow) is impossible: the simulator floors every damper at
# min_damper_setting = 0.1 (vav.py update_settings).
A4_VARIANTS.update({
    "a8_reheat08": dict(_A6B, heat_reheat_share=0.8),           # C2: reheat before air
    "a8_wcold": dict(_A6B, water_reset_min_out_k=273.15),       # C3: full hot water below 0 C
    "a8_hresp": dict(_A6B, heat_respond=True, heat_respond_max_out_k=263.15),  # C4
    "a8_csat": dict(_A6B, cold_sat_when_hot=True, cold_sat_needs_no_heat=True,
                    cold_sat_comfort_only=True, cold_sat_margin_k=1.0),          # H1
    "a8_wkend": dict(_A6B, os_skip_weekend=True),               # O1
    # C5: less air while heating keeps the discharge near its 35 C cap, so less
    # of the >= 30 % outside air is heated per watt the zone receives
    # (diagnose_gas: tempering = 49 % of fairbanks_1 gas, worst while empty).
    "a8_hdmax03": dict(_A6B, heat_damper_max=0.3),
})
# A8 submission: a6b + no optimal-start recovery before weekend mornings.
# 12 scenarios 0.01249 vs a6b 0.01320 (-5.3 %), better on 12/12
# (results/ablation/a8_*.log). Other A8 rules: reheat08 / wcold / hresp ~0 or
# worse (hresp fairbanks_2 +120 %), hdmax03 worse (heating is airflow-limited),
# csat -0.6 % but +2.3 % on denver_7 and phoenix_1.
A4_VARIANTS["a8"] = dict(A4_VARIANTS["a8_wkend"])
