"""Run Behavior Cloning with an explicit schedule-based HVAC shutdown."""

from functools import partial
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

import policy_development as lab
from closed_loop_diagnostics import device_mode_summary, mode_summary, trajectory_tables
from smart_buildings.baselines.all_off import AllOffPolicy
from src.policy_contract import check_action


class EcoShutdownPolicy(lab.BehaviorCloningPolicy):
    """Use BC in comfort or pre-comfort, and the starter kit's OFF action elsewhere."""

    def __init__(self, building_meta_data, action_spec, *, model):
        super().__init__(building_meta_data, action_spec, model=model)
        self.off_policy = AllOffPolicy(building_meta_data, action_spec)
        self.schedule_indices = [
            self.state.index.other[name] for name in ("comfort_mode_now", "comfort_mode_soon")
        ]

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Enforce shutdown in eco and remember exactly what was sent."""
        obs = np.asarray(obs)
        if (obs.shape != (self.state.index.n_obs,) or not np.isfinite(obs).all()
                or (obs[self.schedule_indices] >= 0.5).any()):
            return super().get_action(obs)

        # Advance observations and the fallback PID on the realized trajectory.
        # BC resumes with the actual OFF commands in its historical features.
        _, running, _ = self.state.features(obs)
        self.fallback.get_action(obs)
        action = self.off_policy.get_action(obs)
        previous = self.state.previous_action
        old_running = previous["discrete_action"] if previous is not None else running
        old_age = self.age if self.age is not None else np.full(len(old_running), np.inf)
        seconds = self.options.step_seconds
        self.age = np.where(old_running == 0, old_age + seconds, seconds)
        self.last_fallback_reason = None
        check_action(action, self.meta)
        self.state.remember(action)
        return action


def run_eco_shutdown_trial(repo: Path, model_dir: Path) -> Path:
    """Evaluate the saved BC model with shutdown on its original validation scenario."""
    configuration = json.loads((model_dir / "configuration.json").read_text(encoding="utf-8"))
    manifest = json.loads((model_dir.parents[1] / "manifest.json").read_text(encoding="utf-8"))
    validation = [row for row in manifest["episodes"] if row["split"] == "val"]
    if len(validation) != 1 or [row["episode_id"] for row in validation] != configuration["validation_episodes"]:
        raise ValueError("Model configuration and validation checkpoint do not match.")
    reference = lab.load_episode((repo / validation[0]["checkpoint"]).parent)
    context = reference.context
    if not lab.validate_episode(reference)["eligible"] or context["policy"] != configuration["teacher"]:
        raise ValueError("The teacher checkpoint is invalid or comes from a different teacher.")
    config = repo / "smart_buildings" / "training_scenarios" / context["building"] / context["weather"] / "config.gin"
    weights = joblib.load(model_dir / "model.joblib")
    updated = lab.generate_trajectory(
        config, "ridge_logistic_bc_eco_off", len(reference.steps), context["seed"],
        policy_factory=partial(EcoShutdownPolicy, model=weights),
    )
    timestamps = ["timestamp", "next_timestamp"]
    if (not lab.validate_episode(updated)["eligible"]
            or not np.array_equal(reference.obs[0], updated.obs[0])
            or not reference.steps[timestamps].equals(updated.steps[timestamps])):
        raise ValueError("The trial did not match the reference reset, horizon and timestamps.")

    timeline, commands, _ = trajectory_tables(updated)
    eco = commands["period"].eq("eco")
    if not eco.any() or commands.loc[eco, ["command_sent", "supervisor_echo_next", "equipment_report_next"]].any().any():
        raise ValueError("An AHU or HWS was still ON after an eco shutdown step.")

    original = pd.read_csv(model_dir / "closed_loop.csv")
    if set(original["policy"]) != {configuration["teacher"], "ridge_logistic_bc"} or not (
        original["building"].eq(context["building"]) & original["weather"].eq(context["weather"])
        & original["seed"].eq(context["seed"]) & original["steps"].eq(len(reference.steps))
    ).all():
        raise ValueError("Saved comparison metrics do not match this trial.")
    metrics = pd.concat([original, pd.DataFrame([lab.episode_metrics(updated, anomaly_k=2.0)])],
                        ignore_index=True)
    minutes = context["step_seconds"] / 60
    output = model_dir / "eco_shutdown" / uuid4().hex[:12]
    output.mkdir(parents=True)
    metrics.to_csv(output / "comparison.csv", index=False)
    timeline.to_csv(output / "building_timeline.csv", index=False)
    commands.to_csv(output / "device_commands.csv", index=False)
    modes = mode_summary(timeline, commands, minutes)
    per_mode = timeline.groupby("period")[["reward", "energy_cost", "carbon_kg"]].sum()
    modes.merge(per_mode, on="period", validate="one_to_one").to_csv(output / "mode_summary.csv", index=False)
    device_mode_summary(commands, minutes).to_csv(output / "device_mode_summary.csv", index=False)
    lab.write_json(output / "manifest.json", {
        "validation_episode": context["episode_id"], "seed": context["seed"], "steps": len(timeline),
        "weights": (model_dir / "model.joblib").relative_to(repo),
        "rule": "Turn off all devices when comfort_mode_now and comfort_mode_soon are both false.",
        "eco_steps_verified": int(timeline["period"].eq("eco").sum()),
    })
    return output
