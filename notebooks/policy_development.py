"""Local trajectory experiments and an importable HVAC behavior-cloning policy."""

from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date, tzinfo
from hashlib import sha256
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import os
import random
import re
import shutil
from time import perf_counter
from typing import Any, Callable
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from src.features import zone_band_kelvin, zone_temp_kelvin
from src.policy_contract import PolicyContractError, check_action
from src.units import ActionLayout, ObsUnits


SCHEMA_VERSION = 1
BASELINE_DESCRIPTIONS = {
    "all_off": "Equipment off, minimum air and water setpoints.",
    "bang_bang": "AHU demand from a temperature band, discrete switching and fixed setpoints.",
    "fixed_setpoint": "PID controller using the comfort band throughout the day.",
    "pid": "Uses mean zone temperature per AHU, PID gains and a band deadzone.",
    "pid_water": "Worst-zone PID, economizer, proportional reheat and load-based water reset.",
    "transfer": "Zero-action starter template. Continuous zero represents a midpoint.",
}


def scenario_assets(config_path: Path) -> tuple[Path, list[Path]]:
    """Get the GIN working directory and confirm file references are readable."""
    config = config_path.resolve()
    if config.parent.parent.parent.name != "training_scenarios":
        raise ValueError(f"Expected smart_buildings/training_scenarios/<building>/<weather>/config.gin: {config}")
    root = config.parents[4]
    source = config.read_text(encoding="utf-8")
    assets = [root / name for name in re.findall(r'''['"](smart_buildings/[^'"\n]+\.(?:csv|npy))['"]''', source)]
    assets.extend(config.parent / name for name in ("floor_plan.npy", "zone_map.npy"))
    missing = sorted({str(path) for path in assets if not path.is_file()})
    if missing:
        raise FileNotFoundError(f"Missing GIN dependencies for {config}: {missing}")
    return root, sorted({config, *assets})


@contextmanager
def open_scenario(config_path: Path):
    """Open the starter-kit environment sequentially and restore the working directory."""
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    config = config_path.resolve()
    root, _ = scenario_assets(config)
    previous_cwd = Path.cwd()
    env = None
    try:
        os.chdir(root)
        env = load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        yield env, create_building_meta_data(env, config.parent)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            os.chdir(previous_cwd)


def action_names(layout: ActionLayout) -> tuple[list[str], list[str]]:
    """Names in the action ordering provided by starter-kit metadata."""
    continuous = [""] * layout.n_cont
    for role, devices, groups in (
        ("ahu", layout.index.ahu_ids, (("temperature", layout.ahu_temp),
                                     ("pressure", layout.ahu_pressure),
                                     ("recirculation", layout.ahu_recirc))),
        ("zone", layout.index.zone_ids, (("damper", layout.zone_damper), ("reheat", layout.zone_reheat))),
    ):
        for suffix, indices in groups:
            for index, device in zip(indices, devices, strict=True):
                continuous[index] = f"{role}_{device}_{suffix}"
    continuous[layout.hws_temp] = "hws_temperature"
    continuous[layout.hws_dp] = "hws_pressure"
    if not all(continuous):
        raise ValueError("Unmapped continuous action positions")
    return continuous, [f"ahu_{a}_run" for a in layout.index.ahu_ids] + ["hws_run"]


@dataclass
class Episode:
    context: dict[str, Any]
    meta: dict[str, Any]
    obs: np.ndarray
    cont: np.ndarray
    disc: np.ndarray
    next_obs: np.ndarray
    steps: pd.DataFrame


def generate_trajectory(
    config_path: Path, policy_name: str, n_steps: int, seed: int, *,
    policy_factory: Callable | None = None, progress: bool = True,
) -> Episode:
    """Record one fresh Gymnasium episode and keep the exact actions sent."""
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    config = config_path.resolve()
    random.seed(seed)
    np.random.seed(seed)
    with open_scenario(config) as (env, meta):
        spec = env.action_spec()
        if policy_factory is None:
            from src.pid_plus_workflow import make_policy

            policy = make_policy(policy_name, meta, spec, step_seconds=env.time_step_sec)
        else:
            policy = policy_factory(meta, spec)
        obs, _ = env.reset(seed=seed)
        if callable(reset := getattr(policy, "reset", None)):
            reset()
        current = np.asarray(obs, dtype=np.float32).copy()
        before, after, continuous, discrete, records = [], [], [], [], []
        seconds = float(env.time_step_sec)
        obs_spec = env.observation_spec()
        for step in tqdm(range(n_steps), desc=policy_name, leave=False, disable=not progress):
            timestamp = env.building.current_timestamp
            started = perf_counter()
            action = policy.get_action(current.copy())
            inference_ms = (perf_counter() - started) * 1_000
            check_action(action, meta)
            if not spec["continuous_action"].contains(action["continuous_action"]) or not spec[
                "discrete_action"
            ].contains(action["discrete_action"]):
                raise ValueError(f"{policy_name} violated the environment action spec at step {step}")
            before.append(current)
            continuous.append(action["continuous_action"].copy())
            discrete.append(action["discrete_action"].copy())
            observation, reward, terminated, truncated, _ = env.step(action)
            current = np.asarray(observation, dtype=np.float32).copy()
            after.append(current)
            next_timestamp = env.building.current_timestamp
            info, response = env.get_reward_info_and_response()
            hours = (next_timestamp - timestamp).total_seconds() / 3600
            electrical_w = sum(
                ahu.blower_electrical_energy_rate + abs(ahu.air_conditioning_electrical_energy_rate)
                for ahu in info.air_handler_reward_infos.values()
            ) + sum(b.pump_electrical_energy_rate for b in info.boiler_reward_infos.values()) + sum(
                abs(hp.pump_electrical_energy_rate) + abs(hp.electricity_heating_energy_rate)
                for hp in info.heat_pump_reward_infos.values()
            )
            gas_w = sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())
            occupied = [zone for zone in info.zone_reward_infos.values() if zone.average_occupancy > 0]
            records.append({
                "step": step, "timestamp": timestamp.isoformat(), "next_timestamp": next_timestamp.isoformat(),
                "reward": float(reward), "terminated": bool(terminated), "truncated": bool(truncated),
                "inference_ms": inference_ms, "action_valid": True,
                "electricity_kwh": electrical_w * hours / 1_000, "gas_kwh": gas_w * hours / 1_000,
                "energy_cost": response.electricity_energy_cost + response.natural_gas_energy_cost,
                "carbon_kg": response.carbon_emitted, "occupancy": response.total_occupancy,
                "occupied_zone_count": len(occupied),
                "occupied_zone_violations": sum(
                    not zone.heating_setpoint_temperature <= zone.zone_air_temperature <= zone.cooling_setpoint_temperature
                    for zone in occupied
                ),
                "comfort_regret": response.normalized_productivity_regret,
                "fallback": getattr(policy, "last_fallback_reason", None) or "",
            })
            if terminated or truncated or not np.isfinite(reward) or not np.isfinite(current).all():
                break
        context = {
            "episode_id": uuid4().hex, "building": config.parent.parent.name, "weather": config.parent.name,
            "policy": policy_name, "seed": seed, "requested_steps": n_steps, "step_seconds": seconds,
            "time_zone": str(meta["time_zone"]), "observation_shape": list(obs_spec.shape),
            "observation_low": obs_spec.low, "observation_high": obs_spec.high,
        }
    return Episode(context, meta, np.stack(before), np.stack(continuous), np.stack(discrete),
                   np.stack(after), pd.DataFrame(records))


def validate_episode(episode: Episode, anomaly_k: float = 2.0) -> dict[str, Any]:
    """Report integrity failures separately from temperature diagnostics."""
    ctx, meta, steps = episode.context, episode.meta, episode.steps
    count = len(steps)
    layout = ActionLayout(meta)
    n_obs = layout.index.n_obs
    obs_shapes = episode.obs.shape == episode.next_obs.shape == (count, n_obs)
    shape_checks = obs_shapes and (
        episode.cont.shape == (count, layout.n_cont) and episode.disc.shape == (count, layout.n_disc)
    )
    if not shape_checks or count == 0:
        raise ValueError(f"Malformed or empty episode {ctx['episode_id']}")
    finite = all(np.isfinite(array).all() for array in (episode.obs, episode.next_obs, episode.cont, episode.disc))
    finite_steps = bool(np.isfinite(steps[["reward", "electricity_kwh", "gas_kwh", "energy_cost", "carbon_kg", "inference_ms"]].to_numpy()).all())
    dtype_ok = (
        episode.obs.dtype == episode.next_obs.dtype == episode.cont.dtype == np.dtype("float32")
        and episode.disc.dtype == np.dtype("int32")
    )
    timestamp = pd.to_datetime(steps["timestamp"], utc=True, format="ISO8601", errors="coerce")
    next_timestamp = pd.to_datetime(steps["next_timestamp"], utc=True, format="ISO8601", errors="coerce")
    missing_values = int(steps.isna().sum().sum())
    correct_delta = (next_timestamp - timestamp).dt.total_seconds().eq(ctx["step_seconds"])
    consecutive = np.array_equal(next_timestamp.iloc[:-1].array, timestamp.iloc[1:].array)
    duplicate = int(steps["step"].duplicated().sum() + timestamp.duplicated().sum())
    ordered = np.array_equal(steps["step"], np.arange(count)) and consecutive
    link_ok = np.array_equal(episode.next_obs[:-1], episode.obs[1:])
    terminal_ok = not steps.iloc[:-1][["terminated", "truncated"]].to_numpy().any()
    action_valid = bool(((episode.cont >= layout.norm_lo - 1e-6) & (episode.cont <= layout.norm_hi + 1e-6)).all()
                         and np.isin(episode.disc, (0, 1)).all() and steps["action_valid"].all())
    obs_in_bounds = bool(all(
        ((arr >= np.asarray(ctx["observation_low"]) - 1e-6)
         & (arr <= np.asarray(ctx["observation_high"]) + 1e-6)).all()
        for arr in (episode.obs, episode.next_obs)
    ))
    complete = count == ctx["requested_steps"] and not bool(steps["truncated"].any()) and terminal_ok
    temp = zone_temp_kelvin(episode.obs, layout.index)
    next_temp = zone_temp_kelvin(episode.next_obs, layout.index)
    deltas = np.abs(next_temp - temp)
    temperature_values = deltas[np.isfinite(deltas)]
    names, run_names = action_names(layout)
    run_change = np.count_nonzero(np.diff(episode.disc, axis=0), axis=0)
    switch_hours = (count - 1) * ctx["step_seconds"] / 3600
    daily = timestamp.dt.tz_convert(ctx["time_zone"]).dt.strftime("%Y-%m-%d").value_counts().sort_index()
    return {
        "eligible": bool(finite and finite_steps and dtype_ok and obs_in_bounds and correct_delta.all()
                         and not missing_values and not duplicate and ordered and link_ok and action_valid and complete),
        "steps": count, "shape_ok": shape_checks, "dtype_ok": dtype_ok, "finite": bool(finite and finite_steps),
        "missing_values": missing_values, "duplicate_keys": duplicate,
        "invalid_intervals": int((~correct_delta).sum()), "timestamps_contiguous": bool(ordered),
        "observations_linked": link_ok, "observation_bounds_ok": obs_in_bounds,
        "action_bounds_ok": action_valid, "complete_requested_horizon": complete,
        "steps_by_local_day": daily.to_dict(),
        "constant_actions": [name for name, constant in zip(names, np.ptp(episode.cont, axis=0) <= 1e-6) if constant],
        "discrete_on_fraction": dict(zip(run_names, episode.disc.mean(axis=0))),
        "switches_per_hour": dict(zip(run_names, run_change / switch_hours)) if switch_hours else {},
        "p50_delta_k": float(np.median(temperature_values)) if temperature_values.size else None,
        "p95_delta_k": float(np.percentile(temperature_values, 95)) if temperature_values.size else None,
        "max_delta_k": float(temperature_values.max()) if temperature_values.size else None,
        "anomaly_steps": int(np.count_nonzero((deltas >= anomaly_k).any(axis=1))),
    }


def jsonable(value: Any) -> Any:
    """Convert metadata recursively and preserve named types as explicit strings."""
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {np.inf: "Infinity", -np.inf: "-Infinity"}.get(value, "NaN")
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [jsonable(item) for item in sorted(value)]
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (Path, date)):
        return str(value)
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    # Datetime timezone and holidays are metadata, not model inputs.
    if isinstance(value, tzinfo):
        return str(value)
    if hasattr(value, "items"):
        return jsonable(dict(value.items()))
    raise TypeError(f"Unsupported JSON metadata type: {type(value).__name__}")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")


def episode_frame(episode: Episode) -> pd.DataFrame:
    """Store each building's observation and action ordering alongside its episode."""
    arrays = {"obs": episode.obs, "cont": episode.cont, "disc": episode.disc, "next_obs": episode.next_obs}
    return pd.concat([episode.steps] + [pd.DataFrame(array, columns=[f"{key}_{i}" for i in range(array.shape[1])])
                                       for key, array in arrays.items()], axis=1)


def cached_trajectory(config: Path, policy: str, steps: int, seed: int, split: str,
                      store: Path, regenerate: bool = False, anomaly_k: float = 2.0) -> Episode:
    """Resume by episode checkpoint, keyed by exact inputs, code and settings."""
    root, files = scenario_assets(config)
    project_root = Path(__file__).resolve().parents[1]
    code_files = [Path(__file__).resolve(), *sorted((project_root / "smart_buildings").rglob("*.py")),
                  *sorted((project_root / "src").glob("*.py"))]
    settings = {
        "schema_version": SCHEMA_VERSION, "split": split, "policy": policy, "steps": steps, "seed": seed,
        "anomaly_k": anomaly_k,
        "runtime": {package: version(package) for package in ("numpy", "numba", "pandas", "protobuf")},
        "inputs": {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files},
        "code": {p.relative_to(project_root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in code_files},
    }
    key = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:18]
    output = store / f"{split}_{config.parent.parent.name}_{config.parent.name}_{key}"
    if not regenerate:
        checkpoints = sorted(store.glob(f"{output.name}_*/manifest.json"),
                             key=lambda path: path.stat().st_mtime_ns, reverse=True)
        for checkpoint in checkpoints:
            if json.loads((checkpoint.parent / "validation.json").read_text(encoding="utf-8"))["eligible"]:
                restored = load_episode(checkpoint.parent)
                if validate_episode(restored, anomaly_k)["eligible"]:
                    return restored
    episode = generate_trajectory(config, policy, steps, seed)
    episode.context["split"] = split
    report = validate_episode(episode, anomaly_k)
    # A unique staging directory never shadows a previously completed checkpoint.
    staged = output.with_name(f"{output.name}_{uuid4().hex[:8]}")
    staged.mkdir(parents=True)
    table = episode_frame(episode)
    if importlib.util.find_spec("pyarrow") is not None:
        filename = "trajectory.parquet"
        table.to_parquet(staged / filename, index=False)
    else:
        filename = "trajectory.csv"
        table.to_csv(staged / filename, index=False)
    metadata = {key: value for key, value in episode.meta.items() if key not in {"floor_plan", "zone_map"}}
    maps = {key: episode.meta[key] for key in ("floor_plan", "zone_map") if episode.meta.get(key) is not None}
    np.savez_compressed(staged / "maps.npz", **maps)
    layout = ActionLayout(episode.meta)
    continuous, discrete = action_names(layout)
    write_json(staged / "metadata.json", metadata)
    write_json(staged / "validation.json", report)
    pending_manifest = staged / "manifest.tmp"
    write_json(pending_manifest, {
        "config": settings, "context": episode.context, "table": filename,
        "observation_schema": metadata["observation_field_names"],
        "continuous_schema": continuous, "discrete_schema": discrete,
    })
    pending_manifest.rename(staged / "manifest.json")
    return episode


def load_episode(directory: Path) -> Episode:
    """Read only an episode with a complete manifest and reconstruct dtypes."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config"]["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported data schema in {directory}")
    table_path = directory / manifest["table"]
    table = pd.read_parquet(table_path) if table_path.suffix == ".parquet" else pd.read_csv(table_path, keep_default_na=False)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    with np.load(directory / "maps.npz", allow_pickle=False) as maps:
        meta.update({name: maps[name] for name in maps.files})
    context = manifest["context"]
    for key in ("observation_low", "observation_high"):
        context[key] = np.asarray(context[key], dtype=np.float64)
    obs_count = len(manifest["observation_schema"])
    steps = table.loc[:, ~table.columns.str.match(r"^(obs|next_obs|cont|disc)_\d+$")].copy()
    def matrix(key: str, size: int, dtype: Any) -> np.ndarray:
        return table[[f"{key}_{i}" for i in range(size)]].apply(
            pd.to_numeric, errors="raise",
        ).to_numpy(dtype=dtype)

    return Episode(context, meta, matrix("obs", obs_count, np.float32),
                   matrix("cont", len(manifest["continuous_schema"]), np.float32),
                   matrix("disc", len(manifest["discrete_schema"]), np.int32),
                   matrix("next_obs", obs_count, np.float32), steps)


GLOBAL_FEATURES = (
    "outdoor_k", "hour_sin", "hour_cos", "day_sin", "day_cos", "occupants", "comfort_now",
    "comfort_soon", "building_mean_k", "building_max_cold_k", "building_max_hot_k", "history_present",
)
LOCAL_FEATURES = (
    "mean_k", "max_cold_k", "max_hot_k", "mean_delta_k", "rolling_mean_k", "heat_setpoint_k",
    "cool_setpoint_k", "ahu_running", "previous_action_1", "previous_action_2", "previous_action_3",
)
ROLE_TARGETS = {
    "ahu": (("temperature", "pressure", "recirculation"), True),
    "zone": (("damper", "reheat"), False),
    "hws": (("temperature", "pressure"), True),
}


class FeatureState:
    """Causal, device-level feature extraction shared by fitting and inference."""

    def __init__(self, meta: dict[str, Any], window: int):
        self.meta = meta
        self.layout = ActionLayout(meta)
        self.index = self.layout.index
        self.units = ObsUnits(meta)
        self.zone_positions = {z: i for i, z in enumerate(self.index.zone_ids)}
        ahu_positions = {a: i for i, a in enumerate(self.index.ahu_ids)}
        self.zone_parent = np.array([ahu_positions[self.index.ahu_of_zone[z]] for z in self.index.zone_ids])
        self.ahu_zones = [np.flatnonzero(self.zone_parent == i) for i in range(self.layout.num_ahus)]
        if any(not len(zone) for zone in self.ahu_zones):
            raise ValueError("The policy feature schema requires at least one zone per AHU")
        self.ahu_cont = np.column_stack((self.layout.ahu_temp, self.layout.ahu_pressure, self.layout.ahu_recirc))
        self.zone_cont = np.column_stack((self.layout.zone_damper, self.layout.zone_reheat))
        self.hws_cont = np.array([[self.layout.hws_temp, self.layout.hws_dp]])
        self.cont_positions = {"ahu": self.ahu_cont, "zone": self.zone_cont, "hws": self.hws_cont}
        self.disc_positions = {
            "ahu": np.arange(self.layout.num_ahus), "hws": np.array([self.layout.num_ahus]),
        }
        self.run_fields = np.r_[self.index.ahu_obs("supervisor_run_command"), self.index.other["hws_supervisor_run_command"]]
        self.outdoor_fields = self.index.ahu_obs("outside_air_temperature_sensor")
        self.global_fields = [self.index.other[name] for name in (
            "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000", "num_occupants",
            "comfort_mode_now", "comfort_mode_soon",
        )]
        self.temp_history: deque = deque(maxlen=window)
        self.previous_action: dict[str, np.ndarray] | None = None

    def features(self, obs: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        if obs.shape != (self.index.n_obs,) or not np.isfinite(obs).all():
            raise ValueError("Observation has an invalid shape or contains NaN/Inf")
        temp = zone_temp_kelvin(obs, self.index)
        low, high = zone_band_kelvin(obs, self.index)
        valid_band = low < high
        fallback_band = self.meta["comfort_temp_window"] if obs[self.global_fields[-2]] >= 0.5 else self.meta["eco_temp_window"]
        low = np.where(valid_band, low, fallback_band[0])
        high = np.where(valid_band, high, fallback_band[1])
        cold, hot = np.maximum(low - temp, 0), np.maximum(temp - high, 0)
        delta = temp - self.temp_history[-1] if self.temp_history else np.zeros_like(temp)
        self.temp_history.append(temp.copy())
        rolling = np.mean(self.temp_history, axis=0)
        running = self.units.to_native(obs)[self.run_fields] >= 0.5
        present = self.previous_action is not None
        previous = self.previous_action["continuous_action"] if present else np.zeros(self.layout.n_cont)
        global_row = np.r_[obs[self.outdoor_fields].mean(), obs[self.global_fields],
                           temp.mean(), cold.max(), hot.max(), float(present)]
        zone_local = np.column_stack((
            temp, cold, hot, delta, rolling, low, high, running[self.zone_parent],
            previous[self.zone_cont], np.zeros(len(temp)),
        ))
        local_rows = []
        for i, zones in enumerate(self.ahu_zones):
            local_rows.append(np.r_[temp[zones].mean(), cold[zones].max(), hot[zones].max(),
                                    delta[zones].mean(), rolling[zones].mean(), low[zones].mean(),
                                    high[zones].mean(), running[i], previous[self.ahu_cont[i]]])
        hydronic = np.r_[temp.mean(), cold.max(), hot.max(), delta.mean(), rolling.mean(), low.mean(),
                        high.mean(), running[-1], previous[self.hws_cont[0]], 0.0]
        matrices = {}
        for role, values in (("ahu", np.stack(local_rows)), ("zone", zone_local), ("hws", hydronic[None])):
            matrices[role] = np.column_stack((np.tile(global_row, (len(values), 1)), values))
        demand = np.array([np.maximum(cold[zones], hot[zones]).max() for zones in self.ahu_zones])
        return matrices, running, np.r_[demand, cold.max()]

    def remember(self, action: dict[str, np.ndarray]) -> None:
        self.previous_action = {key: value.copy() for key, value in action.items()}


def feature_batches(episodes: list[Episode], window: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build teacher-forced training rows with fresh history for each episode."""
    matrices = {role: [] for role in ROLE_TARGETS}
    targets = {role: [] for role in ROLE_TARGETS}
    for episode in episodes:
        state = FeatureState(episode.meta, window)
        for obs, cont, disc in zip(episode.obs, episode.cont, episode.disc, strict=True):
            features, _, _ = state.features(obs)
            for role, (_, binary) in ROLE_TARGETS.items():
                continuous = cont[state.cont_positions[role]]
                target = np.column_stack((continuous, disc[state.disc_positions[role]])) if binary else continuous
                matrices[role].append(features[role])
                targets[role].append(target)
            state.remember({"continuous_action": cont, "discrete_action": disc})
    return {role: (np.concatenate(matrices[role]), np.concatenate(targets[role])) for role in ROLE_TARGETS}


def fit_model(episodes: list[Episode], window: int, algorithm: str, seed: int) -> dict[str, Any]:
    """Fit shared Ridge/Logistic or Random Forest heads using only train episodes."""
    if not episodes or any(episode.context.get("split") != "train" for episode in episodes):
        raise ValueError("Training needs eligible train episodes only")
    if algorithm not in {"linear", "forest"}:
        raise ValueError("Use algorithm='linear' or 'forest'")
    heads, bounds = {}, {}
    for role, (features, targets) in feature_batches(episodes, window).items():
        suffixes, binary = ROLE_TARGETS[role]
        heads[role] = []
        bounds[role] = (features.min(axis=0), features.max(axis=0))
        for column in range(len(suffixes) + int(binary)):
            y = targets[:, column]
            classifier = binary and column == len(suffixes)
            if np.ptp(y) <= 1e-7:
                heads[role].append(float(y[0]))
                continue
            if algorithm == "linear":
                estimator = LogisticRegression(max_iter=500, random_state=seed) if classifier else Ridge(alpha=1.0)
                estimator = make_pipeline(StandardScaler(), estimator)
            else:
                tree = RandomForestClassifier if classifier else RandomForestRegressor
                estimator = tree(n_estimators=32, max_depth=12, random_state=seed, n_jobs=1)
            heads[role].append(estimator.fit(features, y.astype(int) if classifier else y))
    return {"schema_version": SCHEMA_VERSION, "window": window, "algorithm": algorithm, "heads": heads,
            "bounds": bounds, "feature_names": GLOBAL_FEATURES + LOCAL_FEATURES}


def predict_action(model: dict[str, Any], features: dict[str, np.ndarray], state: FeatureState) -> dict[str, np.ndarray]:
    """Reassemble predictions in the building's action order."""
    cont = np.empty(state.layout.n_cont, dtype=np.float32)
    disc = np.empty(state.layout.n_disc, dtype=np.int32)
    for role, (suffixes, binary) in ROLE_TARGETS.items():
        inputs = features[role]
        predictions = [np.full(len(inputs), head) if isinstance(head, float) else head.predict(inputs)
                       for head in model["heads"][role]]
        cont[state.cont_positions[role]] = np.column_stack(predictions[:len(suffixes)])
        if binary:
            discrete = predictions[-1]
            if not np.isin(discrete, (0, 1)).all():
                raise PolicyContractError(f"Classifier for {role} returned a non-binary command")
            disc[state.disc_positions[role]] = discrete.astype(np.int32)
    if not np.isfinite(cont).all():
        raise PolicyContractError("Regressor returned NaN or Inf")
    return {"continuous_action": np.clip(cont, state.layout.norm_lo, state.layout.norm_hi).astype(np.float32),
            "discrete_action": disc}


def offline_metrics(model: dict[str, Any], episodes: list[Episode]) -> pd.DataFrame:
    """Measure imitation quality on recorded inputs with teacher-forced history."""
    rows = []
    for episode in episodes:
        state = FeatureState(episode.meta, model["window"])
        predicted_cont, predicted_disc = [], []
        for obs, cont, disc in zip(episode.obs, episode.cont, episode.disc, strict=True):
            features, _, _ = state.features(obs)
            action = predict_action(model, features, state)
            check_action(action, episode.meta)
            predicted_cont.append(action["continuous_action"])
            predicted_disc.append(action["discrete_action"])
            state.remember({"continuous_action": cont, "discrete_action": disc})
        p_cont, p_disc = np.stack(predicted_cont), np.stack(predicted_disc)
        cont_names, disc_names = action_names(state.layout)
        context = {key: episode.context[key] for key in ("episode_id", "building", "weather", "split")}
        for i, name in enumerate(cont_names):
            actual, proposed = episode.cont[:, i], p_cont[:, i]
            rows.append({**context, "kind": "continuous", "action": name,
                         "mae": mean_absolute_error(actual, proposed),
                         "rmse": np.sqrt(mean_squared_error(actual, proposed))})
        for i, name in enumerate(disc_names):
            actual, proposed = episode.disc[:, i], p_disc[:, i]
            rows.append({**context, "kind": "discrete", "action": name,
                         "accuracy": accuracy_score(actual, proposed),
                         "f1": f1_score(actual, proposed, zero_division=0) if np.any(actual) else np.nan,
                         "positive_labels": int(np.count_nonzero(actual))})
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ControlOptions:
    hysteresis: bool = False
    minimum_duration: bool = False
    smoothing: bool = False
    rate_limit: bool = False
    comfort_fallback: bool = False
    ood_fallback: bool = False
    start_k: float = 0.30
    stop_k: float = 0.10
    urgent_k: float = 2.0
    min_on_minutes: float = 20
    min_off_minutes: float = 15
    alpha: float = 0.5
    max_normalized_change_per_5min: float = 0.2
    ood_fraction: float = 0.25
    step_seconds: int = 300

    def __post_init__(self):
        if not 0 <= self.stop_k < self.start_k < self.urgent_k:
            raise ValueError("Require 0 <= stop_k < start_k < urgent_k")
        if not 0 < self.alpha <= 1 or not 0 <= self.ood_fraction <= 1:
            raise ValueError("Invalid smoothing alpha or OOD fraction")
        if min(self.step_seconds, self.min_on_minutes, self.min_off_minutes, self.max_normalized_change_per_5min) <= 0:
            raise ValueError("Timing and action limits must be positive")


class BehaviorCloningPolicy:
    """Metadata-based controller compatible with the starter-kit get_action contract."""

    def __init__(self, building_meta_data, action_spec, *, model: dict[str, Any], options: ControlOptions = ControlOptions()):
        if model["schema_version"] != SCHEMA_VERSION or tuple(model["feature_names"]) != GLOBAL_FEATURES + LOCAL_FEATURES:
            raise ValueError("Model feature schema is incompatible")
        self.meta = building_meta_data
        self.spec = action_spec
        self.model = model
        self.options = options
        self.reset()

    def reset(self) -> None:
        self.state = FeatureState(self.meta, self.model["window"])
        self.fallback = PIDWaterResetPolicy(self.meta, self.spec)
        self.last_fallback_reason = None
        self.age = None

    def _out_of_distribution(self, features: dict[str, np.ndarray]) -> bool:
        for role, matrix in features.items():
            low, high = self.model["bounds"][role]
            margin = np.maximum(0.25 * (high - low), 0.25)
            if np.mean((matrix < low - margin) | (matrix > high + margin)) > self.options.ood_fraction:
                return True
        return False

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs)
        previous = self.state.previous_action
        self.last_fallback_reason = None
        if obs.shape != (self.state.index.n_obs,) or not np.isfinite(obs).all():
            if previous is None:
                raise ValueError("Cannot initialize a policy from an invalid observation")
            self.last_fallback_reason = "invalid_observation_hold"
            return {key: value.copy() for key, value in previous.items()}
        features, running, demand = self.state.features(obs)
        baseline = self.fallback.get_action(obs)
        options = self.options
        old = previous["discrete_action"] if previous is not None else running.astype(np.int32)
        if self.age is None:
            self.age = np.full(len(old), np.inf)
        using_baseline = False
        if options.comfort_fallback and demand.max() >= options.urgent_k:
            self.last_fallback_reason = "comfort"
            using_baseline = True
        elif options.ood_fallback and self._out_of_distribution(features):
            self.last_fallback_reason = "ood"
            using_baseline = True
        if using_baseline:
            action = baseline
        else:
            try:
                action = predict_action(self.model, features, self.state)
                check_action(action, self.meta)
            except (ValueError, FloatingPointError, PolicyContractError):
                self.last_fallback_reason = "invalid_prediction"
                action = baseline
                using_baseline = True
        continuous = action["continuous_action"].copy()
        discrete = action["discrete_action"].copy()
        if not using_baseline:
            if options.hysteresis:
                start_block = (old == 0) & (demand < options.start_k)
                stop_block = (old == 1) & (demand > options.stop_k)
                discrete[start_block | stop_block] = old[start_block | stop_block]
            if options.minimum_duration:
                limit = np.where(old == 1, options.min_on_minutes, options.min_off_minutes) * 60
                locked = self.age < limit
                locked &= ~((old == 0) & (demand >= options.urgent_k))
                discrete[locked] = old[locked]
            if previous is not None:
                old_cont = previous["continuous_action"]
                if options.smoothing:
                    continuous = old_cont + options.alpha * (continuous - old_cont)
                if options.rate_limit:
                    limit = options.max_normalized_change_per_5min * options.step_seconds / 300
                    continuous = old_cont + np.clip(continuous - old_cont, -limit, limit)
        self.age = np.where(discrete == old, self.age + options.step_seconds, options.step_seconds)
        result = {"continuous_action": continuous.astype(np.float32), "discrete_action": discrete.astype(np.int32)}
        check_action(result, self.meta)
        self.state.remember(result)
        return result


def episode_metrics(episode: Episode, anomaly_k: float) -> dict[str, Any]:
    """Local diagnostic metrics; the full-horizon value is a per-scenario proxy."""
    from score_leaderboard import BASELINE_STEPS

    diagnostics = validate_episode(episode, anomaly_k)
    steps = episode.steps
    ctx = episode.context
    n_occupied = steps["occupied_zone_count"].sum()
    mean_reward = float(steps["reward"].mean())
    return {
        **{key: ctx[key] for key in ("building", "weather", "policy", "seed")},
        "steps": len(steps), "eligible": diagnostics["eligible"],
        "total_reward": float(steps["reward"].sum()), "mean_reward": mean_reward,
        "local_scenario_loss": abs(mean_reward) if diagnostics["eligible"] and len(steps) == BASELINE_STEPS
        and ctx["step_seconds"] == 300 else np.nan,
        "electricity_kwh": steps["electricity_kwh"].sum(), "gas_kwh": steps["gas_kwh"].sum(),
        "energy_cost": steps["energy_cost"].sum(), "carbon_kg": steps["carbon_kg"].sum(),
        "occupied_zone_violation_rate": steps["occupied_zone_violations"].sum() / n_occupied if n_occupied else np.nan,
        "switches_per_hour_total": sum(diagnostics["switches_per_hour"].values()),
        "switches_per_hour_by_device": diagnostics["switches_per_hour"],
        "p95_delta_k": diagnostics["p95_delta_k"], "max_delta_k": diagnostics["max_delta_k"],
        "action_valid_fraction": steps["action_valid"].mean(), "mean_inference_ms": steps["inference_ms"].mean(),
        "fallback_fraction": steps["fallback"].ne("").mean(),
    }


def export_bundle(destination: Path, project: Path, model: dict[str, Any], options: ControlOptions,
                  config: dict[str, Any], results: pd.DataFrame) -> Path:
    """Write an offline, importable research bundle with no notebook globals."""
    destination.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, destination / "model.joblib", compress=3)
    write_json(destination / "policy.json", asdict(options))
    write_json(destination / "experiment.json", config)
    write_json(destination / "feature_schema.json", {
        "schema_version": SCHEMA_VERSION, "names": model["feature_names"], "history_window": model["window"],
        "role_targets": ROLE_TARGETS,
    })
    results.to_csv(destination / "evaluation.csv", index=False)
    shutil.copy2(Path(__file__), destination / "policy_development.py")
    for relative in (
        "LICENSE", "NOTICE", "src/__init__.py", "src/features.py", "src/units.py", "src/policy_contract.py",
        "smart_buildings/__init__.py", "smart_buildings/baselines/pid.py", "smart_buildings/baselines/pid_plus.py",
    ):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project / relative, target)
    (destination / "transfer_policy.py").write_text(
        '"""Starter-kit research entry point. Load only trusted local model artifacts."""\n'
        'import json\nfrom pathlib import Path\n\nimport joblib\n'
        'from policy_development import BehaviorCloningPolicy, ControlOptions\n\n\n'
        'class TransferPolicy(BehaviorCloningPolicy):\n'
        '    def __init__(self, building_meta_data, action_spec):\n'
        '        root = Path(__file__).resolve().parent\n'
        '        model = joblib.load(root / "model.joblib")\n'
        '        options = ControlOptions(**json.loads((root / "policy.json").read_text(encoding="utf-8")))\n'
        '        super().__init__(building_meta_data, action_spec, model=model, options=options)\n',
        encoding="utf-8",
    )
    return destination
