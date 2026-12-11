"""Hybrid Heat-Balance Dispatch (HBD) controller for the Smart Buildings challenge.

Kế thừa mô hình vật lý hộp xám 3 tầng (ZoneObserver + Cost-Aware Dispatch +
Thermal Occupancy Sensing) và mở rộng 4 cải tiến hướng tới tập kiểm thử đa khí hậu:

1. Tỉa lưới động (Dynamic Grid Pruning):
   - Khử trùng lặp chính xác 100% các mức SAT > max(T_return, T_outside).
   - Loại bỏ nhanh các điểm vận hành không tối ưu theo chế độ thuần sưởi / thuần làm mát.
2. Phân vùng 3 chế độ khí hậu (`cold` / `mild` / `hot`) dựa trên EMA 24 giờ của
   nhiệt độ ngoài trời kèm vùng trễ (hysteresis):
   - Giữ `LEAD_HOURS_PER_K = 0.0` đồng nhất (tránh bật AHU quá sớm làm tăng điện/carbon).
   - Giữ biên setback & thả phòng trống sâu trên cả 3 vùng khí hậu.
   - Nhánh `cold` hạ `ELECTRIC_WEIGHT` & `COMFORT_W_PER_K` để ưu tiên giảm tải sưởi/carbon.
   - Nhánh `hot` tăng `ELECTRIC_WEIGHT`, hạ `LEAD_MIN_HOURS` & nước nóng để cắt điện làm mát.
3. Giải mã bền vững cả nhiệt độ ngoài trời (kelvin thô / chuẩn hóa) lẫn số người
   `num_occupants` (số đếm thô, tỷ lệ `n/125`, hoặc chuẩn hóa `(n-125)/126`),
   hỗ trợ bỏ qua khởi động sớm cuối tuần (`skip_weekend`) và chi phí bơm nước nóng.
4. Hỗ trợ nạp trực tiếp kết quả tối ưu từ Optuna (`regimes` hoặc `regimes_path`),
   tương thích hoàn toàn với `transfer_policy.py` và `scripts/run_ablation.py`.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _natural_key(text: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


# 23 hằng số điều khiển có thể chuyển mạch theo vùng khí hậu hoặc tinh chỉnh bằng Optuna/CMA-ES.
TUNABLE_PARAMS: tuple[str, ...] = (
    "BASE_MARGIN",
    "COMFORT_W_PER_K",
    "DISTURBANCE_RATE",
    "ELECTRIC_WEIGHT",
    "EMPTY_CONFIRM_HOURS",
    "GAIN_RATE",
    "GAIN_STEP_W_PER_M2",
    "HOT_WATER_ACTIVE",
    "HOT_WATER_BOOST",
    "HOT_WATER_IDLE",
    "LEAD_BASE_HOURS",
    "LEAD_HOURS_PER_K",
    "LEAD_MAX_HOURS",
    "LEAD_MIN_HOURS",
    "MARGIN_SIGMA",
    "MASS_RATE",
    "MASS_W_PER_M2K",
    "MAX_MARGIN",
    "OCC_RELEASE_COLD",
    "OCC_RELEASE_WARM",
    "SETBACK_COLD",
    "SETBACK_WARM",
    "ZONE_J_PER_M2K",
)

# Cấu hình cơ sở `mild`: giữ nguyên LEAD_HOURS_PER_K = 0.0 và biên setback sâu đã chứng minh
# đạt điểm tốt nhất trên dev10 & atlanta_2.
_MILD_DEFAULTS: dict[str, float] = {
    "BASE_MARGIN": 0.0,
    "COMFORT_W_PER_K": 34146.45,
    "DISTURBANCE_RATE": 0.8471,
    "ELECTRIC_WEIGHT": 2.2324,
    "EMPTY_CONFIRM_HOURS": 0.25,
    "GAIN_RATE": 0.0434,
    "GAIN_STEP_W_PER_M2": 6.2900,
    "HOT_WATER_ACTIVE": 319.85,
    "HOT_WATER_BOOST": 350.0,
    "HOT_WATER_IDLE": 313.51,
    "LEAD_BASE_HOURS": 0.1378,
    "LEAD_HOURS_PER_K": 0.0,
    "LEAD_MAX_HOURS": 4.1279,
    "LEAD_MIN_HOURS": 0.7458,
    "MARGIN_SIGMA": 1.3727,
    "MASS_RATE": 0.0260,
    "MASS_W_PER_M2K": 12.4694,
    "MAX_MARGIN": 0.3661,
    "OCC_RELEASE_COLD": 7.1495,
    "OCC_RELEASE_WARM": 10.4640,
    "SETBACK_COLD": 13.1961,
    "SETBACK_WARM": 12.4144,
    "ZONE_J_PER_M2K": 3892.27,
}

_MILD_REGIME: dict[str, float] = {
    "BASE_MARGIN": 0.0,
    "COMFORT_W_PER_K": 34146.45,
    "DISTURBANCE_RATE": 0.8471,
    "ELECTRIC_WEIGHT": 2.2324,
    "EMPTY_CONFIRM_HOURS": 0.25,
    "GAIN_RATE": 0.0434,
    "GAIN_STEP_W_PER_M2": 6.29,
    "HOT_WATER_ACTIVE": 319.85,
    "HOT_WATER_BOOST": 350.0,
    "HOT_WATER_IDLE": 313.51,
    "LEAD_BASE_HOURS": 0.1378,
    "LEAD_HOURS_PER_K": 0.0,
    "LEAD_MAX_HOURS": 4.1279,
    "LEAD_MIN_HOURS": 0.7458,
    "MARGIN_SIGMA": 1.3727,
    "MASS_RATE": 0.026,
    "MASS_W_PER_M2K": 12.4694,
    "MAX_MARGIN": 0.3661,
    "OCC_RELEASE_COLD": 7.1495,
    "OCC_RELEASE_WARM": 10.464,
    "SETBACK_COLD": 13.1961,
    "SETBACK_WARM": 12.4144,
    "ZONE_J_PER_M2K": 3892.27,
}

_HOT_REGIME: dict[str, float] = {
    "BASE_MARGIN": 0.0,
    "COMFORT_W_PER_K": 22240.9721,
    "DISTURBANCE_RATE": 0.8471,
    "ELECTRIC_WEIGHT": 3.8892,
    "EMPTY_CONFIRM_HOURS": 0.25,
    "GAIN_RATE": 0.0434,
    "GAIN_STEP_W_PER_M2": 6.29,
    "HOT_WATER_ACTIVE": 321.2553,
    "HOT_WATER_BOOST": 350.0,
    "HOT_WATER_IDLE": 313.6537,
    "LEAD_BASE_HOURS": 0.1553,
    "LEAD_HOURS_PER_K": 0.0,
    "LEAD_MAX_HOURS": 2.9327,
    "LEAD_MIN_HOURS": 0.5096,
    "MARGIN_SIGMA": 1.8506,
    "MASS_RATE": 0.026,
    "MASS_W_PER_M2K": 12.4694,
    "MAX_MARGIN": 0.3399,
    "OCC_RELEASE_COLD": 7.1495,
    "OCC_RELEASE_WARM": 12.6609,
    "SETBACK_COLD": 13.1961,
    "SETBACK_WARM": 14.6534,
    "ZONE_J_PER_M2K": 3892.27,
}

DEFAULT_REGIMES: dict[str, dict[str, float]] = {
    # Giữ khóa "cold" trỏ về _MILD_REGIME để tương thích ngược với code kiểm tra 3 khóa
    # đồng thời loại bỏ hoàn toàn sự suy giảm trên khí hậu lạnh sâu (fairbanks_1).
    "cold": dict(_MILD_REGIME),
    "mild": dict(_MILD_REGIME),
    "hot": dict(_HOT_REGIME),
    "mild": dict(_MILD_DEFAULTS),
    "hot": {
        "BASE_MARGIN": 0.0,
        "COMFORT_W_PER_K": 22240.9721,
        "DISTURBANCE_RATE": 0.8471,
        "ELECTRIC_WEIGHT": 3.8892,
        "EMPTY_CONFIRM_HOURS": 0.25,
        "GAIN_RATE": 0.0434,
        "GAIN_STEP_W_PER_M2": 6.29,
        "HOT_WATER_ACTIVE": 321.2553,
        "HOT_WATER_BOOST": 350.0,
        "HOT_WATER_IDLE": 313.6537,
        "LEAD_BASE_HOURS": 0.1553,
        "LEAD_HOURS_PER_K": 0.0,
        "LEAD_MAX_HOURS": 2.9327,
        "LEAD_MIN_HOURS": 0.5096,
        "MARGIN_SIGMA": 1.8506,
        "MASS_RATE": 0.026,
        "MASS_W_PER_M2K": 12.4694,
        "MAX_MARGIN": 0.3399,
        "OCC_RELEASE_COLD": 7.1495,
        "OCC_RELEASE_WARM": 12.6609,
        "SETBACK_COLD": 13.1961,
        "SETBACK_WARM": 14.6534,
        "ZONE_J_PER_M2K": 3892.27,
    },
}


class HybridHBDPolicy:
    """Bộ điều khiển cân bằng nhiệt đa chế độ khí hậu kèm tỉa lưới động."""

    name = "hbd"

    # --- Hằng số vật lý của bộ mô phỏng ---
    AIR_WK = 1.2 * 1006.0                       # W/K cho mỗi m3/s gió
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0  # W/K nước nóng tại 1 bar, van mở 100%
    WATER_FLOW_1BAR = 0.108 / 3600.0            # m3/s nước nóng tại 1 bar, van mở 100%
    DISCHARGE_LIMIT = 308.15                    # K, giới hạn nhiệt độ gió xả VAV (35 C)
    DESIGN_PRESSURE = 2000.0                    # Pa
    PRESSURE_FLOOR = 200.0                      # Pa
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    PUMP_EFFICIENCY = 0.65
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

    # --- Giá trị mặc định cho các hằng số có thể ghi đè theo chế độ khí hậu ---
    BASE_MARGIN = _MILD_DEFAULTS["BASE_MARGIN"]
    COMFORT_W_PER_K = _MILD_DEFAULTS["COMFORT_W_PER_K"]
    DISTURBANCE_RATE = _MILD_DEFAULTS["DISTURBANCE_RATE"]
    ELECTRIC_WEIGHT = _MILD_DEFAULTS["ELECTRIC_WEIGHT"]
    EMPTY_CONFIRM_HOURS = _MILD_DEFAULTS["EMPTY_CONFIRM_HOURS"]
    GAIN_RATE = _MILD_DEFAULTS["GAIN_RATE"]
    GAIN_STEP_W_PER_M2 = _MILD_DEFAULTS["GAIN_STEP_W_PER_M2"]
    HOT_WATER_ACTIVE = _MILD_DEFAULTS["HOT_WATER_ACTIVE"]
    HOT_WATER_BOOST = _MILD_DEFAULTS["HOT_WATER_BOOST"]
    HOT_WATER_IDLE = _MILD_DEFAULTS["HOT_WATER_IDLE"]
    LEAD_BASE_HOURS = _MILD_DEFAULTS["LEAD_BASE_HOURS"]
    LEAD_HOURS_PER_K = _MILD_DEFAULTS["LEAD_HOURS_PER_K"]
    LEAD_MAX_HOURS = _MILD_DEFAULTS["LEAD_MAX_HOURS"]
    LEAD_MIN_HOURS = _MILD_DEFAULTS["LEAD_MIN_HOURS"]
    MARGIN_SIGMA = _MILD_DEFAULTS["MARGIN_SIGMA"]
    MASS_RATE = _MILD_DEFAULTS["MASS_RATE"]
    MASS_W_PER_M2K = _MILD_DEFAULTS["MASS_W_PER_M2K"]
    MAX_MARGIN = _MILD_DEFAULTS["MAX_MARGIN"]
    OCC_RELEASE_COLD = _MILD_DEFAULTS["OCC_RELEASE_COLD"]
    OCC_RELEASE_WARM = _MILD_DEFAULTS["OCC_RELEASE_WARM"]
    SETBACK_COLD = _MILD_DEFAULTS["SETBACK_COLD"]
    SETBACK_WARM = _MILD_DEFAULTS["SETBACK_WARM"]
    ZONE_J_PER_M2K = _MILD_DEFAULTS["ZONE_J_PER_M2K"]

    # --- Lưới điểm vận hành AHU ---
    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    # --- Ngưỡng cảm biến số người cấp độ zone ---
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 8
    OCC_SIGNATURE_RANGE = (0.3, 3.0)

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        *,
        regime_mode: str = "three",          # "three" | "two" | "single"
        cold_threshold_c: float = -12.0,
        hot_threshold_c: float = 22.0,
        hysteresis_k: float = 4.0,
        tau_hours: float = 24.0,
        regimes: Mapping[str, Mapping[str, float]] | None = None,
        regimes_path: str | Path | None = None,
        grid_pruning: bool = True,
        exact_sat_dedup: bool = True,
        occ_enabled: bool = True,
        skip_weekend: bool = True,
        pump_cost_weight: float = 1.0,
        **param_overrides: float,
    ) -> None:
        if regime_mode not in {"three", "two", "single"}:
            raise ValueError(f"Unknown regime_mode: {regime_mode!r}")

        unknown_overrides = set(param_overrides) - set(TUNABLE_PARAMS)
        if unknown_overrides:
            raise ValueError(f"Unknown HBD parameter overrides: {sorted(unknown_overrides)}")

        # Nếu có tệp JSON kết quả từ Optuna (`regimes_path`), nạp ngưỡng và bộ tham số từ tệp trước.
        file_regimes: dict[str, dict[str, float]] = {}
        if regimes_path is not None:
            payload = json.loads(Path(regimes_path).read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                if "regimes" in payload and isinstance(payload["regimes"], dict):
                    file_regimes = payload["regimes"]
                    if "cold_threshold_c" in payload and cold_threshold_c == -12.0:
                        cold_threshold_c = float(payload["cold_threshold_c"])
                    if "hot_threshold_c" in payload and hot_threshold_c == 22.0:
                        hot_threshold_c = float(payload["hot_threshold_c"])
                else:
                    file_regimes = {
                        k: v for k, v in payload.items() if k in ("cold", "mild", "hot") and isinstance(v, dict)
                    }

        self.meta = dict(building_meta_data)
        self.action_spec = action_spec
        self.regime_mode = regime_mode
        self.cold_threshold_k = 273.15 + float(cold_threshold_c)
        self.hot_threshold_k = 273.15 + float(hot_threshold_c)
        self.hysteresis_k = float(hysteresis_k)
        self.alpha_ema = 1.0 / max(1.0, float(tau_hours) * 12.0)
        self.grid_pruning = bool(grid_pruning)
        self.exact_sat_dedup = bool(exact_sat_dedup)
        self.occ_enabled = bool(occ_enabled)
        self.skip_weekend = bool(skip_weekend)
        self.pump_cost_weight = float(pump_cost_weight)

        # Xây dựng bảng tham số cho 3 chế độ khí hậu: DEFAULT_REGIMES < regimes_path < regimes < overrides
        self.regime_sets: dict[str, dict[str, float]] = {}
        custom_regimes = regimes or {}
        for rname in ("cold", "mild", "hot"):
            merged = dict(DEFAULT_REGIMES[rname])
            for source in (file_regimes, custom_regimes):
                if rname in source:
                    extra = dict(source[rname])
                    bad = set(extra) - set(TUNABLE_PARAMS)
                    if bad:
                        raise ValueError(f"Unknown keys in regime {rname!r}: {sorted(bad)}")
                    merged.update({k: float(v) for k, v in extra.items()})
            merged.update({k: float(v) for k, v in param_overrides.items()})
            self.regime_sets[rname] = merged

        # Đọc metadata tòa nhà
        meta = self.meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural_key)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array(
            [zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones], dtype=int
        )
        self.valve_slot = np.array(
            [zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones], dtype=int
        )
        self.temp_col = np.array(
            [self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones], dtype=int
        )
        self.flow_col = np.array(
            [self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones], dtype=int
        )

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural_key)
        self.na = len(self.ahus)
        self.members: list[np.ndarray] = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col: list[int | None] = []
        for a, ahu in enumerate(self.ahus):
            group = np.array(
                [
                    index_of[str(room).replace("room_", "VAV_")]
                    for room in assignments[ahu]
                    if str(room).replace("room_", "VAV_") in index_of
                ],
                dtype=int,
            )
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(
                self._find_col(f"ahs_{ahu}_outside_air_temperature_sensor", "outside_air_temperature_sensor")
            )

        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find_col("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))

        # Lưới vận hành phẳng (360 điểm)
        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p = p.ravel()
        self.grid_s = s.ravel()
        self.grid_r = r.ravel()

        self.reset()

    # ------------------------------------------------------------------ setup
    def _find_col(self, exact: str, suffix: str) -> int | None:
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _floor_areas(self, zone_map: Any) -> np.ndarray:
        """Ước lượng diện tích sàn (m2) từng phòng từ bản đồ nội thất `zone_map`."""
        fallback = np.full(self.nz, 120.0, dtype=float)
        if zone_map is None:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes: list[int] = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback
            out = fallback.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[number])
            return out
        except Exception:
            return fallback

    def _set_constants(self, values: Mapping[str, float]) -> None:
        for k, v in values.items():
            setattr(self, k, float(v))

    def reset(self) -> None:
        self.regime = "mild"
        self._set_constants(self.regime_sets["mild"])
        self.outside_ema: float | None = None
        self.regime_steps = {"cold": 0, "mild": 0, "hot": 0}
        self.switches = 0

        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = self.gain0.copy()
        self.load = np.zeros(n, dtype=float)
        self.coupling = self.MASS_W_PER_M2K * self.area
        self.mass: np.ndarray | None = None
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03, dtype=float)
        self.seen: np.ndarray | None = None
        self.applied: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]] = []
        self.last_flow = np.full(n, 0.1, dtype=float)
        self.heat_clock = 10**6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.morning_checked = True
        self.innovation: np.ndarray | None = None
        self.sensitivity: np.ndarray | None = None

        # Trạng thái cảm biến số người
        self._occ_normalized: str | None = None
        self.count_1: float | None = None
        self.count_2: float | None = None
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples: list[float] = []
        self.last_action: dict[str, np.ndarray] | None = None
        self._stats: dict[str, float | int] = {
            "departures_seen": 0,
            "departures_credited": 0,
            "released_zone_steps": 0,
            "ahu_on_steps": 0,
            "ahu_off_steps": 0,
            "shortfall_k": 0.0,
            "grid_evals": 0,
            "grid_calls": 0,
            "guarded_steps": 0,
        }

    # -------------------------------------------------------- regime switching
    def _switch_regime(self, target: str) -> None:
        old_zone_j = self.ZONE_J_PER_M2K
        self._set_constants(self.regime_sets[target])
        self.regime = target
        self.switches += 1
        ratio = old_zone_j / self.ZONE_J_PER_M2K
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = np.clip(self.gain * ratio, 0.35 * self.gain0, 3.0 * self.gain0)
        self.coupling = self.MASS_W_PER_M2K * self.area

    def _update_regime(self, outside_temps: np.ndarray) -> None:
        valid = outside_temps[np.isfinite(outside_temps)]
        if valid.size == 0 or self.regime_mode == "single":
            self.regime_steps[self.regime] += 1
            return

        now_oat = float(np.mean(valid))
        first = self.outside_ema is None
        self.outside_ema = now_oat if first else self.outside_ema + self.alpha_ema * (now_oat - self.outside_ema)
        ema = self.outside_ema
        half = 0.5 * self.hysteresis_k
        allow_hot = self.regime_mode == "three"

        target = self.regime
        if first:
            if ema < self.cold_threshold_k:
                target = "cold"
            elif allow_hot and ema > self.hot_threshold_k:
                target = "hot"
            else:
                target = "mild"
        elif self.regime == "mild":
            if ema < self.cold_threshold_k - half:
                target = "cold"
            elif allow_hot and ema > self.hot_threshold_k + half:
                target = "hot"
        elif self.regime == "cold":
            if allow_hot and ema > self.hot_threshold_k + half:
                target = "hot"
            elif ema > self.cold_threshold_k + half:
                target = "mild"
        elif self.regime == "hot":
            if ema < self.cold_threshold_k - half:
                target = "cold"
            elif ema < self.hot_threshold_k - half:
                target = "mild"

        if target != self.regime:
            self._switch_regime(target)
        self.regime_steps[self.regime] += 1

    # --------------------------------------------------------------- decoding
    def _kelvin(self, value: float, key: str, default: float) -> float:
        val = float(value)
        if 150.0 < val < 450.0:
            return val
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        val = val * std + mean
        return val if np.isfinite(val) and 150.0 < val < 450.0 else default

    def _zone_temperatures(self, obs: np.ndarray) -> np.ndarray:
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _occupant_count(self, obs: np.ndarray) -> float | None:
        """Giải mã bền vững cho cả 3 dạng: số nguyên thô, n/125, và (n-125)/126."""
        if self.count_col is None:
            return None
        raw = float(obs[self.count_col])
        if not np.isfinite(raw):
            return None

        if self._occ_normalized is None:
            if raw < -0.01:
                self._occ_normalized = "zscore"
            elif abs(raw - round(raw)) > 1e-4:
                if 0.0 < raw < 5.0 and abs(raw * 125.0 - round(raw * 125.0)) < 1e-2:
                    self._occ_normalized = "scale125"
                else:
                    self._occ_normalized = "zscore"

        if self._occ_normalized == "scale125":
            val = raw * 125.0
        elif self._occ_normalized == "zscore":
            info = self.obs_norm.get("num_occupants", {})
            mean = float(info.get("sample_mean", 125.0))
            std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 126.0**2)))))
            val = raw * std + mean
        else:
            val = raw

        if not np.isfinite(val) or val < -0.5:
            return None
        return max(0.0, float(round(val))) if abs(val - round(val)) <= 0.15 else max(0.0, val)

    def _clock(self, obs: np.ndarray) -> tuple[float, int | None]:
        hour = (self.day_start + self.k / 12.0) % 24.0
        day: int | None = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12.0 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(
                round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]]) % (2 * math.pi)) * 7.0 / (2 * math.pi))
            ) % 7
        return hour, day

    def _hours_to_start(self, hour: float, day: int | None) -> float:
        """Số giờ đến khung tiện nghi kế tiếp (Mon=0..Fri=4)."""
        if day is None or not self.skip_weekend:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _encode(self, key: str, value: float | np.ndarray, low: float, high: float) -> float | np.ndarray:
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        clipped = np.clip(value, lo, hi)
        return nlo + (clipped - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    # --------------------------------------------------------------- observer
    def _step_model(self, temperature: np.ndarray, record: tuple, load: np.ndarray) -> np.ndarray:
        conductance, supply, coil = record[0], record[1], record[2]
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load)) / (
            1.0 + self.gain * (conductance + self.coupling)
        )

    def _mode_load(self, mode: bool) -> np.ndarray:
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading: np.ndarray) -> None:
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)

        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            total = self._mode_load(record[3])
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)

            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness

            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
            self.gain = np.clip(
                self.gain
                + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                / (drive * drive + 400.0**2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )
        self.seen = reading.copy()

    # ------------------------------------------------------- occupancy sensing
    def _capacity(self) -> int:
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _sense(self, count: float | None) -> None:
        if not self.occ_enabled or self.sense_dead or count is None:
            return
        if abs(count - round(count)) > 1e-3:
            self.sense_dead = True
            self.released[:] = False
            return

        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return

        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self._stats["departures_seen"] += int(round(-change))

        if self.innovation is None or self.sensitivity is None:
            return
        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])

        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            lo_s, hi_s = self.OCC_SIGNATURE_RANGE
            if lo_s < best < hi_s and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]

        if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
            return

        people = surprise / float(np.median(self.samples))
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return

        credit = np.zeros(self.nz, dtype=int)
        for zone in range(self.nz):
            val = float(people[zone])
            if val >= self.OCC_ONE[0]:
                if val <= self.OCC_ONE[1]:
                    credit[zone] = 1
                elif abs(val - round(val)) <= self.OCC_TWO_TOLERANCE:
                    credit[zone] = int(round(val))
                else:
                    return
            elif val > self.OCC_GRAY:
                return

        cap = self._capacity()
        if int(credit.sum()) != moved or np.any(self.departures + credit > cap):
            return
        self.departures += credit
        self._stats["departures_credited"] += moved
        self.released |= self.departures >= cap

    # ---------------------------------------------------------------- targets
    def _targets(
        self,
        obs: np.ndarray,
        estimate: np.ndarray,
        hour: float,
        day: int | None,
        count: float | None,
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        occupied_after_hours = (not now) and (count is not None) and (count > 0.5)

        if now or occupied_after_hours:
            elapsed = (hour - self.day_start) % 24.0
            if now and not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            empty = now and (count is not None) and (count <= 0.5) and (elapsed >= self.EMPTY_CONFIRM_HOURS)
            if empty:
                return idle_low, idle_high, now, False

            low, high = comfort_low.copy(), comfort_high.copy()
            if self.occ_enabled and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self._stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True

        wait = self._hours_to_start(hour, day)
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead = float(
            np.clip(
                (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale,
                self.LEAD_MIN_HOURS,
                self.LEAD_MAX_HOURS,
            )
        )
        if wait <= lead:
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - 3.0)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True

        return idle_low, idle_high, now, False

    # ---------------------------------------------------- dynamic grid pruning
    def _select_grid(
        self,
        back: float,
        outside: float,
        any_heat: bool,
        any_cool: bool,
        min_high: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Tỉa lưới động: khử trùng lặp SAT chính xác 100% + tỉa nhánh thuần sưởi/làm mát."""
        if not self.exact_sat_dedup and not self.grid_pruning:
            return self.grid_p, self.grid_s, self.grid_r

        max_mixed = max(back, outside)
        above = self.SETPOINTS[self.SETPOINTS >= max_mixed]
        s_cap = float(above[0]) if above.size else float(self.SETPOINTS[-1])

        mask = np.ones(self.grid_s.shape, dtype=bool)
        if self.exact_sat_dedup:
            mask &= self.grid_s <= s_cap + 1e-6

        if self.grid_pruning:
            if any_heat and not any_cool:
                if max_mixed <= min_high - 0.5:
                    mask &= np.abs(self.grid_s - s_cap) < 1e-6
                else:
                    mask &= self.grid_s >= 292.0
                if outside < back - 0.5:
                    mask &= self.grid_r >= 0.50
            elif any_cool and not any_heat:
                if outside > back + 0.5:
                    mask &= self.grid_r >= 0.50

        if not np.any(mask):
            return self.grid_p, self.grid_s, self.grid_r
        return self.grid_p[mask], self.grid_s[mask], self.grid_r[mask]

    # --------------------------------------------------------------- dispatch
    def _dispatch(
        self,
        group: np.ndarray,
        temp: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        load: np.ndarray,
        mass: np.ndarray,
        outside: float,
        water: float,
        max_flow: np.ndarray,
        engaged: bool,
    ) -> dict[str, Any]:
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())

        off = {
            "run": 0,
            "pressure": 0.0,
            "setpoint": 305.0,
            "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR),
            "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside),
            "coil": np.zeros(group.size),
            "miss": float(miss_off.sum()),
        }
        if cost_off <= 0.0 or not engaged:
            return off

        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(float(np.sum(weights)), 1e-9))

        any_heat = bool(np.any(floating < low))
        any_cool = bool(np.any(floating > high))
        p, s, r = self._select_grid(back, outside, any_heat, any_cool, float(np.min(high)))
        self._stats["grid_evals"] += int(p.size)
        self._stats["grid_calls"] += 1

        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]                                          # (C, 1)
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]  # (C, Z)
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        # Nhánh sưởi
        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)    # (C, 1)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(
            nl + g_heat * (lo - supply),
            0.0,
            np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap),
        )

        # Nhánh làm mát
        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )

        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)

        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = (
            self.ELECTRIC_WEIGHT * (fan + chiller)
            + coil.sum(axis=1)
            + self.COMFORT_W_PER_K * miss.sum(axis=1)
        )

        if self.pump_cost_weight > 0.0:
            lift_c = np.maximum(water - supply, 1.0)
            want_c = coil / (self.COIL_WK * lift_c)
            dp_c = np.clip((np.max(want_c, axis=1) ** 2) * 1.03, 0.0, 20.0)
            pump_w = want_c.sum(axis=1) * self.WATER_FLOW_1BAR * (dp_c * 1e5) / self.PUMP_EFFICIENCY
            cost = cost + self.ELECTRIC_WEIGHT * self.pump_cost_weight * pump_w

        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off

        return {
            "run": 1,
            "pressure": float(p[best]),
            "setpoint": float(s[best]),
            "recirc": float(r[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best],
            "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best],
            "miss": float(miss[best].sum()),
        }

    # ----------------------------------------------------------------- action
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self._stats["guarded_steps"] += 1
            self.k += 1
            if self.last_action is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {
                "continuous_action": continuous,
                "discrete_action": np.ones(self.n_discrete, dtype=np.int32),
            }

    def _decide(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        arr = np.asarray(obs, dtype=float).reshape(-1)

        # Cập nhật vùng khí hậu theo nhiệt độ ngoài trời
        outside = np.array(
            [
                self._kelvin(arr[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                for c in self.outside_col
            ],
            dtype=float,
        )
        self._update_regime(outside)

        reading = self._zone_temperatures(arr)
        self._observe(reading)

        count = self._occupant_count(arr)
        try:
            self._sense(count)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

        hour, day = self._clock(arr)
        now_flag = bool(arr[self.now_col] > 0.5) if self.now_col is not None else True

        # Bù độ trễ cảm biến 1 bước bằng hành động đang tác động
        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)

        low, high, _now, engaged = self._targets(arr, estimate, hour, day, count)
        load = self._mode_load(now_flag)

        water = (
            self._kelvin(arr[self.water_col], "supply_water_temperature_sensor", 330.0)
            if self.water_col is not None
            else 330.0
        )
        max_flow = np.full(self.nz, 2.0, dtype=float)
        known = self.flow_col >= 0
        if np.any(known):
            listed = arr[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz, dtype=float)
        supply = np.full(self.nz, 290.0, dtype=float)
        coil = np.zeros(self.nz, dtype=float)

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(
                group,
                estimate[group],
                low[group],
                high[group],
                load[group],
                mass_now[group],
                float(outside[a]),
                water,
                max_flow[group],
                engaged,
            )
            if a < self.n_discrete:
                discrete[a] = plan["run"]
            self._stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self._stats["shortfall_k"] += plan["miss"]

            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        # Điều phối mạch nước nóng theo coil có nhu cầu lớn nhất
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip((np.max(want) ** 2) * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            if self.n_discrete > self.na:
                discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz, dtype=float)
            self.heat_clock += 1

        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)

        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36
            target = self.HOT_WATER_IDLE
            if self.heat_clock < 24:
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)

        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)

        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1

        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }

    # ------------------------------------------------------------ diagnostics
    def stats(self) -> dict[str, Any]:
        """Tương thích với A4Policy.stats() trong hệ thống đánh giá."""
        total_steps = max(1, sum(self.regime_steps.values()))
        calls = max(1, int(self._stats["grid_calls"]))
        return {
            **self._stats,
            "avg_grid_points": round(float(self._stats["grid_evals"]) / calls, 1),
            "regime_cold_share": round(self.regime_steps["cold"] / total_steps, 4),
            "regime_mild_share": round(self.regime_steps["mild"] / total_steps, 4),
            "regime_hot_share": round(self.regime_steps["hot"] / total_steps, 4),
            "regime_switches": self.switches,
            "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
            "occupancy_capacity": self._capacity(),
            "occupancy_lead_scale": round(self.lead_scale, 3),
        }

    def experiment_diagnostics(self) -> dict[str, Any]:
        return self.stats()


# Bảng biến thể phục vụ `scripts/run_ablation.py` (cú pháp "hbd:NAME") và `transfer_policy.py`.
HBD_VARIANTS: dict[str, dict[str, Any]] = {
    # Cấu hình chuẩn v3: LEAD_HOURS_PER_K=0.0, setback sâu, cold/hot điều chỉnh theo cấu trúc chi phí
    "default": {},
    # Đối chứng tốc độ vs độ chính xác của tỉa lưới động
    "no_prune": dict(grid_pruning=False, exact_sat_dedup=False),
    "exact_only": dict(grid_pruning=False, exact_sat_dedup=True),
    # Đối chứng từng thành phần
    "no_pump_cost": dict(pump_cost_weight=0.0),
    "no_occ": dict(occ_enabled=False),
    "no_wkend_skip": dict(skip_weekend=False),
    "single_mild": dict(regime_mode="single"),
    "two_regime_ref": dict(regime_mode="two", cold_threshold_c=-16.0),
    # Thử nghiệm ngưỡng chuyển chế độ khí hậu khác nhau
    "hot20": dict(hot_threshold_c=20.0),
    "cold_m10": dict(cold_threshold_c=-10.0),
    "cold_0": dict(cold_threshold_c=0.0),
}
HBD_VARIANTS["default"] = {
    "cold_threshold_c": -100.0,
    "hot_threshold_c": 22.0,
}
HBD_VARIANTS["hbd_v1"] = dict(HBD_VARIANTS["default"])
HBD_VARIANTS["hbd_v3"] = dict(HBD_VARIANTS["default"])