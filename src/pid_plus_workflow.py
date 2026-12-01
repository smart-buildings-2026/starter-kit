"""Shared PID Plus policies and rollouts for notebooks and Python callers.

Importing this module defines functions and classes. Call the collection
functions explicitly after choosing data paths, a split, and a policy.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from src.features import zone_band_kelvin, zone_temp_kelvin
from src.policy_contract import check_action
from src.units import ActionLayout, DAMPER_FLOOR_NATIVE, ObsUnits


def find_repo_root() -> Path:
    """Tìm repo từ biến môi trường, thư mục làm việc hoặc source đã gắn trên Kaggle."""
    required = (
        "src/policy_contract.py",
        "configs/splits.yaml",
        "smart_buildings/baselines/pid_plus.py",
    )

    def missing_files(root):
        """Liệt kê các tệp mốc còn thiếu để xác nhận đây là thư mục gốc của dự án."""
        return [name for name in required if not (root / name).is_file()]

    configured = os.getenv("SMART_BUILDINGS_REPO_ROOT")
    if configured:
        root = Path(configured).expanduser().resolve()
        missing = missing_files(root)
        if missing:
            raise FileNotFoundError(
                f"SMART_BUILDINGS_REPO_ROOT={root} is missing: {', '.join(missing)}"
            )
        return root

    cwd = Path.cwd()
    for candidate in (cwd, *cwd.parents):
        if not missing_files(candidate):
            return candidate

    inputs = Path("/kaggle/input")
    if inputs.is_dir():
        roots = set()
        # Accept dataset mounts and optional nested project folders.
        for depth in range(7):
            for marker in inputs.glob("*/" * depth + "configs/splits.yaml"):
                candidate = marker.parent.parent.resolve()
                if not missing_files(candidate):
                    roots.add(candidate)
        if len(roots) == 1:
            return roots.pop()
        if roots:
            choices = "\n".join(str(root) for root in sorted(roots))
            raise ValueError(
                "Multiple project roots found. Set SMART_BUILDINGS_REPO_ROOT to one of:\n"
                + choices
            )
        raise FileNotFoundError(
            "Project source not found under /kaggle/input. Attach the project source "
            "as a Kaggle input with configs/, src/, and smart_buildings/, then rerun "
            "setup. Set SMART_BUILDINGS_REPO_ROOT if the source is mounted elsewhere."
        )

    raise FileNotFoundError(
        "Project source not found. Open the notebook from the repository or set "
        "SMART_BUILDINGS_REPO_ROOT to the repository directory."
    )


def resolve_run_paths(repo_root: Path) -> tuple[Path, Path]:
    """Chọn thư mục dữ liệu và đầu ra theo môi trường local hoặc Kaggle."""
    competition_root = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
    default_data = competition_root if (competition_root / "smart_buildings").is_dir() else repo_root
    data_root = Path(os.getenv("SMART_BUILDINGS_DATA_ROOT", str(default_data))).expanduser().resolve()
    working = Path("/kaggle/working")
    output_root = (working if working.is_dir() else repo_root / "data") / "pid_plus_trajectories"
    return data_root, output_root


def load_splits(repo_root: Path) -> dict:
    """Đọc danh sách building/weather của từng split từ cấu hình dự án."""
    with (repo_root / "configs" / "splits.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def make_policy(policy_name: str, metadata: dict, action_spec, *, step_seconds: float = 300):
    """Tạo policy mới từ registry hoặc từ biến thể ổn định trong module này."""
    if policy_name == "pid_water_stable":
        return StablePIDWaterPolicy(metadata, action_spec, step_seconds=step_seconds)

    # Keep the simulator-heavy evaluator import out of module initialization.
    from smart_buildings.evaluate import POLICY_MAP

    if policy_name not in POLICY_MAP:
        available = ", ".join(sorted([*POLICY_MAP, "pid_water_stable"]))
        raise ValueError(f"Unknown policy {policy_name!r}. Available: {available}")
    return POLICY_MAP[policy_name](metadata, action_spec)


def validate_collection_scenario(splits: dict, split: str, building: str, weather: str) -> None:
    """Giới hạn thu dữ liệu vào các cặp building/weather hợp lệ của train hoặc val."""
    if split not in {"train", "val"} or weather not in splits[split].get(building, []):
        raise ValueError(f"Scenario {building}/{weather} is outside the selected train/val split.")


@dataclass(frozen=True)
class StabilitySettings:
    """Các ngưỡng nhiệt độ, thời gian giữ trạng thái và tốc độ đổi setpoint."""
    start_error_k: float = 0.30
    stop_error_k: float = 0.10
    urgent_error_k: float = 2.0
    min_on_minutes: float = 20.0
    min_off_minutes: float = 15.0
    stop_confirm_minutes: float = 10.0
    temp_change_per_5min: float = 0.20
    flow_change_per_5min: float = 0.15


SETTINGS = StabilitySettings()


class StablePIDWaterPolicy(PIDWaterResetPolicy):
    """PID Water với hysteresis, thời gian giữ ON/OFF và giới hạn đổi setpoint."""

    USE_SENSOR_BAND = True

    def __init__(self, building_meta_data, action_spec, *, step_seconds=300, settings=SETTINGS):
        """Đọc mapping thiết bị và đổi các giới hạn điều khiển sang đơn vị mỗi timestep."""
        super().__init__(building_meta_data, action_spec)
        self.settings = settings
        self.layout = ActionLayout(building_meta_data)
        self.obs_units = ObsUnits(building_meta_data)
        self.index = self.layout.index
        if not np.isfinite(step_seconds) or step_seconds <= 0:
            raise ValueError("step_seconds must be positive and finite")
        if not 0 <= settings.stop_error_k < settings.start_error_k < settings.urgent_error_k:
            raise ValueError("Require stop_error_k < start_error_k < urgent_error_k")
        if min(settings.min_on_minutes, settings.min_off_minutes, settings.stop_confirm_minutes) <= 0:
            raise ValueError("ON/OFF and confirmation durations must be positive")
        if min(settings.temp_change_per_5min, settings.flow_change_per_5min) <= 0:
            raise ValueError("Ramp rates must be positive")
        self.min_on = int(np.ceil(settings.min_on_minutes * 60 / step_seconds))
        self.min_off = int(np.ceil(settings.min_off_minutes * 60 / step_seconds))
        self.stop_confirm = int(np.ceil(settings.stop_confirm_minutes * 60 / step_seconds))
        flow = settings.flow_change_per_5min * step_seconds / 300
        thermal = settings.temp_change_per_5min * step_seconds / 300
        self.max_change = np.full(self.layout.n_cont, flow, dtype=np.float32)
        self.max_change[np.r_[self.layout.ahu_temp, self.layout.hws_temp]] = thermal

        zone_position = {z: i for i, z in enumerate(self.index.zone_ids)}
        self.zones = [
            np.array([zone_position[z] for z in self.index.zones_of_ahu[a]], dtype=int)
            for a in self.index.ahu_ids
        ]
        self.run_fields = run_command_fields(self.index)
        self.sensor_fields = np.empty(self.layout.n_cont, dtype=int)
        self.sensor_fields[self.layout.ahu_temp] = self.index.ahu_obs("supply_air_temperature_setpoint")
        self.sensor_fields[self.layout.ahu_pressure] = self.index.ahu_obs(
            "supply_air_static_pressure_setpoint"
        )
        self.sensor_fields[self.layout.ahu_recirc] = self.index.ahu_obs(
            "recirculation_percentage_command"
        )
        self.sensor_fields[self.layout.zone_damper] = self.index.zone_obs["damper"]
        self.sensor_fields[self.layout.zone_reheat] = self.index.zone_obs["reheat"]
        self.sensor_fields[self.layout.hws_temp] = self.index.other["hws_supply_water_temperature_setpoint"]
        self.sensor_fields[self.layout.hws_dp] = self.index.other["hws_differential_pressure_setpoint"]
        self.floor = self.layout.norm_lo.astype(np.float32, copy=True)
        native_floor = self.layout.native_lo.copy()
        native_floor[self.layout.zone_damper] = DAMPER_FLOOR_NATIVE
        self.floor[self.layout.zone_damper] = self.layout.to_normalized(native_floor)[
            self.layout.zone_damper
        ]

    @property
    def name(self):
        """Trả về khóa dùng để nhận diện biến thể PID Water ổn định."""
        return "pid_water_stable"

    def reset(self):
        """Xóa tích lũy PID và trạng thái giữ lệnh trước khi bắt đầu episode mới."""
        super().reset()
        self._water_integral = 0.0
        self.previous = None
        self.running = None

    def _initialize_from_observation(self, obs):
        """Khởi tạo trạng thái ON/OFF và setpoint gần nhất từ cảm biến đầu episode."""
        native = self.obs_units.to_native(obs)
        self.running = native[self.run_fields] >= 0.5
        self.previous = self.layout.to_normalized(native[self.sensor_fields])
        self.age = np.where(self.running, 0, self.min_off)
        self.quiet = np.zeros(self.layout.n_disc, dtype=int)

    def get_action(self, obs):
        """Tính action PID rồi áp dụng hysteresis và giới hạn tốc độ đổi lệnh."""
        obs = np.asarray(obs)
        if obs.shape != (self.index.n_obs,):
            raise ValueError(f"Unexpected observation shape: {obs.shape}")
        if not np.isfinite(obs).all():
            if self.previous is None:
                raise ValueError("Initial observation contains NaN or inf")
            return {
                "continuous_action": self.previous.copy(),
                "discrete_action": self.running.astype(np.int32),
            }
        if self.previous is None:
            self._initialize_from_observation(obs)

        raw = super().get_action(obs)
        check_action(raw, self.metadata)
        request = raw["discrete_action"].astype(bool)
        target = raw["continuous_action"].copy()
        layout = self.layout
        k = layout.num_ahus
        s = self.settings
        temperature = zone_temp_kelvin(obs, self.index)
        heating, cooling = zone_band_kelvin(obs, self.index)
        band_valid = np.isfinite(heating) & np.isfinite(cooling) & (heating < cooling)
        in_comfort = obs[self.index.other["comfort_mode_now"]] >= 0.5
        default_band = self.comfort_temp_window if in_comfort else self.eco_temp_window
        heating = np.where(band_valid, heating, default_band[0])
        cooling = np.where(band_valid, cooling, default_band[1])
        cold = np.maximum(0.0, heating - temperature)
        hot = np.maximum(0.0, temperature - cooling)
        cold_by_ahu = np.array([cold[z].max(initial=0.0) for z in self.zones])
        error = np.array([np.maximum(cold[z], hot[z]).max(initial=0.0) for z in self.zones])

        next_running = self.running.copy()
        inactive_flow = []
        for i, zone in enumerate(self.zones):
            pressure = layout.ahu_pressure[i]
            dampers = layout.zone_damper[zone]
            reheat = layout.zone_reheat[zone]
            flow_indices = np.r_[pressure, dampers]
            threshold = s.stop_error_k if self.running[i] else s.start_error_k
            urgent = error[i] >= s.urgent_error_k
            wanted = error[i] > threshold
            self.quiet[i] = 0 if wanted else self.quiet[i] + 1

            # PID uses minimum supply-air temperature as an off placeholder.
            # Keep the previous air temperature during a controlled coast-down.
            if not request[i]:
                target[layout.ahu_temp[i]] = self.previous[layout.ahu_temp[i]]
                target[layout.ahu_recirc[i]] = self.previous[layout.ahu_recirc[i]]
            if not wanted or not self.running[i]:
                target[flow_indices] = self.floor[flow_indices]
            if not wanted or not self.running[i]:
                target[reheat] = self.floor[reheat]

            at_floor = np.all(self.previous[flow_indices] <= self.floor[flow_indices] + 1e-5)
            if not self.running[i]:
                inactive_flow.extend(flow_indices)
                next_running[i] = at_floor and wanted and (urgent or self.age[i] >= self.min_off)
            elif not wanted and at_floor and self.age[i] >= self.min_on and self.quiet[i] >= self.stop_confirm:
                next_running[i] = False

        pump = k
        active_cold = cold_by_ahu[next_running[:k]].max(initial=0.0)
        pump_threshold = s.stop_error_k if self.running[pump] else s.start_error_k
        pump_urgent = active_cold >= s.urgent_error_k
        pump_wanted = active_cold > pump_threshold
        self.quiet[pump] = 0 if pump_wanted else self.quiet[pump] + 1
        if not pump_wanted or not self.running[pump]:
            target[layout.hws_dp] = self.floor[layout.hws_dp]
        pump_at_floor = self.previous[layout.hws_dp] <= self.floor[layout.hws_dp] + 1e-5
        if not self.running[pump]:
            inactive_flow.append(layout.hws_dp)
            next_running[pump] = pump_at_floor and pump_wanted and (
                pump_urgent or self.age[pump] >= self.min_off
            )
        elif not pump_wanted and (
            self.age[pump] >= self.min_on
            and self.quiet[pump] >= self.stop_confirm
            and pump_at_floor
        ):
            next_running[pump] = False

        if not next_running[pump] or not self.running[pump]:
            target[layout.zone_reheat] = self.floor[layout.zone_reheat]
        target[layout.zone_damper] = np.maximum(
            target[layout.zone_damper], self.floor[layout.zone_damper]
        )
        # Slew-limit commands only. Measured temperatures are never smoothed.
        delta = np.clip(target - self.previous, -self.max_change, self.max_change)
        continuous = np.clip(self.previous + delta, layout.norm_lo, layout.norm_hi).astype(np.float32)
        # With equipment off, pre-position its flow setpoints in one step.
        # An ON transition still waits until those commands have reached the floor.
        continuous[inactive_flow] = self.floor[inactive_flow]
        self.age = np.where(next_running == self.running, self.age + 1, 1)
        self.running = next_running
        self.previous = continuous
        return {"continuous_action": continuous.copy(), "discrete_action": next_running.astype(np.int32)}


def run_command_fields(index):
    """Trả về chỉ số quan sát lệnh ON/OFF theo thứ tự AHU rồi đến HWS."""
    return np.r_[index.ahu_obs("supervisor_run_command"), index.other["hws_supervisor_run_command"]]


def collect_trajectory(building: str, weather: str, policy_name: str, n_steps: int,
                       seed: int, split: str, run_dir: Path, source_sha: str | None,
                       anomaly_k: float = 2.0, *, data_root: Path, splits: dict) -> dict:
    """Sinh một episode, kiểm tra transition, rồi lưu NPZ, CSV và manifest."""
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    validate_collection_scenario(splits, split, building, weather)
    if n_steps < 1 or anomaly_k <= 0:
        raise ValueError("Use a positive step count and anomaly threshold.")

    relative = Path("smart_buildings", "training_scenarios", building, weather, "config.gin")
    config = data_root / relative
    contents = config.read_text(encoding="utf-8")
    asset_paths = re.findall(r"""['"](smart_buildings/[^'"]+\.(?:csv|npy))['"]""", contents)
    required = {config.parent / "floor_plan.npy", config.parent / "zone_map.npy"}
    required.update(data_root / path for path in asset_paths)
    missing = sorted(str(path) for path in required if not path.is_file())
    if missing:
        raise FileNotFoundError(f"Missing scenario assets: {missing}")
    input_hashes = {
        path.relative_to(data_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(required | {config})
    }

    episode_id = f"{split}__{building}__{weather}__{policy_name}__s{seed}__n{n_steps}"
    episode_dir = run_dir / episode_id
    if episode_dir.exists():
        raise FileExistsError(episode_dir)
    previous_cwd = Path.cwd()
    random.seed(seed)
    np.random.seed(seed)
    env = None
    try:
        os.chdir(data_root)
        env = load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, config.parent)
        layout = ActionLayout(meta)
        index = layout.index
        units = ObsUnits(meta)
        command_fields = run_command_fields(index)
        seconds = float(env.time_step_sec)
        interval = pd.Timedelta(seconds=seconds)
        spec = env.action_spec()
        policy = make_policy(policy_name, meta, spec, step_seconds=seconds)

        obs, _ = env.reset(seed=seed)
        current = np.array(obs, dtype=np.float32, copy=True)
        observations = [current]
        sent_cont, sent_disc, observed_disc, rows = [], [], [], []
        if current.shape != (index.n_obs,) or not np.isfinite(current).all():
            raise ValueError(f"{episode_id}: invalid reset observation")
        observed_disc.append((units.to_native(current)[command_fields] >= 0.5).astype(np.int32))
        start = pd.Timestamp(env.building.current_timestamp)
        previous_end = None
        previous_command = observed_disc[0]
        for step in range(n_steps):
            timestamp = pd.Timestamp(env.building.current_timestamp)
            if current.shape != (index.n_obs,) or not np.isfinite(current).all():
                raise ValueError(f"{episode_id}: invalid observation before step {step}")
            action = policy.get_action(current.copy())
            check_action(action, meta)
            continuous = action["continuous_action"].copy()
            discrete = action["discrete_action"].copy()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            after = np.array(next_obs, dtype=np.float32, copy=True)
            if after.shape != current.shape:
                raise ValueError(f"{episode_id}: unexpected next observation shape at step {step}")
            next_timestamp = pd.Timestamp(env.building.current_timestamp)
            valid_interval = bool(next_timestamp - timestamp == interval)
            consecutive = bool(
                timestamp == start + step * interval
                and (previous_end is None or timestamp == previous_end)
            )
            valid_sensor = bool(np.isfinite(after).all())
            valid = valid_interval and consecutive and valid_sensor and np.isfinite(reward)
            switched = discrete != previous_command
            delta = np.abs(zone_temp_kelvin(after, index) - zone_temp_kelvin(current, index))
            max_delta = float(delta.max()) if valid_sensor else np.nan
            _, reward_response = env.get_reward_info_and_response()
            rows.append({
                "step": step,
                "timestamp": timestamp.isoformat(),
                "next_timestamp": next_timestamp.isoformat(),
                "valid_interval": valid_interval,
                "is_consecutive": consecutive,
                "valid_timestep": bool(valid),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "comfort_mode_next": bool(after[index.other["comfort_mode_now"]] >= 0.5),
                "occupancy": reward_response.total_occupancy,
                "comfort_regret": reward_response.normalized_productivity_regret,
                "energy_cost": reward_response.electricity_energy_cost + reward_response.natural_gas_energy_cost,
                "carbon_emitted": reward_response.carbon_emitted,
                "any_device_switch": bool(switched.any()),
                "max_abs_delta_k": max_delta,
                "temperature_anomaly": bool(valid_sensor and max_delta >= anomaly_k),
            })
            sent_cont.append(continuous)
            sent_disc.append(discrete)
            observed_disc.append((units.to_native(after)[command_fields] >= 0.5).astype(np.int32))
            observations.append(after)
            current = after
            previous_command = discrete
            previous_end = next_timestamp
            if terminated or truncated or not valid_sensor or not np.isfinite(reward):
                break
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            os.chdir(previous_cwd)

    episode = pd.DataFrame(rows)
    obs_array = np.stack(observations)
    disc_array = np.stack(sent_disc)
    observed_array = np.stack(observed_disc)
    temperatures_k = zone_temp_kelvin(obs_array, index)
    delta_k = np.abs(np.diff(temperatures_k, axis=0))
    valid = episode["valid_timestep"].to_numpy(dtype=bool)
    switch = episode["any_device_switch"].to_numpy(dtype=bool)
    commanded_changes = np.diff(np.vstack([observed_array[0], disc_array]), axis=0) != 0
    observed_changes = np.diff(observed_array, axis=0) != 0
    labels = [f"ahu_{ahu}" for ahu in index.ahu_ids] + ["hws"]
    hours = valid.sum() * seconds / 3600
    flat = delta_k[valid].ravel()

    def p95(values):
        """Tính P95 cho tập mẫu khác rỗng để bảng có thể ghi JSON."""
        return float(np.percentile(values, 95)) if values.size else None

    complete = len(episode) == n_steps and bool(valid.all()) and not bool(episode["truncated"].any())
    summary = {
        "schema_version": 1, "run_id": run_dir.name, "episode_id": episode_id,
        "source_sha": source_sha, "scenario_config": relative.as_posix(),
        "input_sha256": input_hashes,
        "runtime": {
            "python": sys.version.split()[0],
            **{package: version(package) for package in ("numpy", "numba", "pandas", "protobuf")},
        },
        "split": split, "building": building, "weather": weather,
        "policy": policy_name, "seed": seed, "step_seconds": seconds,
        "requested_steps": n_steps, "completed_steps": len(episode), "valid_steps": int(valid.sum()),
        "complete": complete, "anomaly_threshold_k": anomaly_k,
        "settings": asdict(SETTINGS) if policy_name == "pid_water_stable" else None,
        "total_reward": float(episode["reward"].sum()) if complete else None,
        "mean_occupied_comfort_regret": (
            float(episode.loc[valid & (episode["occupancy"] > 0), "comfort_regret"].mean())
            if (valid & (episode["occupancy"] > 0)).any() else None
        ),
        "energy_cost_valid_steps": float(episode.loc[valid, "energy_cost"].sum()),
        "carbon_valid_steps": float(episode.loc[valid, "carbon_emitted"].sum()),
        "p50_delta_k": float(np.median(flat)) if flat.size else None,
        "p95_delta_k": p95(flat),
        "max_delta_k": float(flat.max()) if flat.size else None,
        "p95_delta_on_switch_k": p95(delta_k[valid & switch]),
        "p95_delta_without_switch_k": p95(delta_k[valid & ~switch]),
        "anomaly_step_fraction": float(episode.loc[valid, "temperature_anomaly"].mean()) if hours else None,
        "command_switches_per_hour": dict(zip(labels, (commanded_changes[valid].sum(axis=0) / hours).tolist())) if hours else None,
        "observed_switches_per_hour": dict(zip(labels, (observed_changes[valid].sum(axis=0) / hours).tolist())) if hours else None,
    }

    episode_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        episode_dir / "trajectory.npz", obs=obs_array, cont=np.stack(sent_cont), disc=disc_array,
        observed_disc=observed_array, reward=episode["reward"].to_numpy(dtype=np.float64),
        valid_timestep=valid, zone_temperature_k=temperatures_k, abs_delta_k=delta_k,
    )
    episode.to_csv(episode_dir / "steps.csv", index=False)
    manifest = {
        **summary,
        "observation_field_names": list(meta["observation_field_names"]),
        "zone_ids": [int(zone) for zone in index.zone_ids],
        "zone_ahu_by_id": {str(zone): int(ahu) for zone, ahu in index.ahu_of_zone.items()},
        "discrete_device_order": labels,
        "continuous_action_indices": {
            "ahu_temperature": layout.ahu_temp.tolist(), "ahu_pressure": layout.ahu_pressure.tolist(),
            "ahu_recirculation": layout.ahu_recirc.tolist(), "hws_temperature": layout.hws_temp,
            "hws_differential_pressure": layout.hws_dp, "zone_damper": layout.zone_damper.tolist(),
            "zone_reheat": layout.zone_reheat.tolist(),
        },
    }
    (episode_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def read_source_sha(repo_root: Path) -> str | None:
    """Đọc Git SHA để truy vết lượt chạy, nếu bản mã nguồn có metadata Git."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_comparison(repo_root: Path, data_root: Path, output_root: Path, splits: dict,
                   split: str, scenarios, policies, seeds, n_steps: int) -> pd.DataFrame:
    """Chạy các tổ hợp scenario/policy/seed và lưu bảng so sánh dưới một run ID."""
    source_sha = read_source_sha(repo_root)
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    run_dir = output_root / run_id
    summaries = [
        collect_trajectory(
            building, weather, policy_name, n_steps, seed, split, run_dir, source_sha,
            data_root=data_root, splits=splits,
        )
        for (building, weather), policy_name, seed in product(scenarios, policies, seeds)
    ]
    if not summaries:
        raise ValueError("At least one scenario, policy and seed are required.")
    comparison = pd.DataFrame(summaries)
    comparison.drop(columns=["settings"]).to_csv(run_dir / "comparison.csv", index=False)
    return comparison
