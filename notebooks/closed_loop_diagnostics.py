"""Compare actual closed-loop commands and zone temperatures by schedule."""

from functools import partial
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

import policy_development as lab
from src.features import zone_band_kelvin, zone_temp_kelvin
from src.pid_plus_workflow import run_command_fields
from src.units import ActionLayout, ObsUnits


def trajectory_tables(episode: lab.Episode) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return step, device and zone tables without re-running the simulator."""
    layout = ActionLayout(episode.meta)
    index = layout.index
    fields = run_command_fields(index)
    status_fields = np.r_[index.ahu_obs("supply_fan_run_command"), index.other["hws_run_status"]]
    units = ObsUnits(episode.meta)
    before_native = units.to_native(episode.obs)
    next_native = units.to_native(episode.next_obs)
    before_command = np.vstack((before_native[0, fields] >= 0.5, episode.disc[:-1]))
    sent = episode.disc
    supervisor_next = next_native[:, fields] >= 0.5
    equipment_next = next_native[:, status_fields] >= 0.5
    _, devices = lab.action_names(layout)

    temperature = zone_temp_kelvin(episode.obs, index) - 273.15
    temperature_next = zone_temp_kelvin(episode.next_obs, index) - 273.15
    heating_k, cooling_k = zone_band_kelvin(episode.obs, index)
    heating_next_k, cooling_next_k = zone_band_kelvin(episode.next_obs, index)
    heating, cooling = heating_k - 273.15, cooling_k - 273.15
    heating_next, cooling_next = heating_next_k - 273.15, cooling_next_k - 273.15
    now = episode.obs[:, index.other["comfort_mode_now"]] >= 0.5
    soon = episode.obs[:, index.other["comfort_mode_soon"]] >= 0.5
    timeline = episode.steps.copy()
    timeline.insert(0, "policy", episode.context["policy"])
    timeline["schedule"] = np.where(now, "comfort", "eco")
    timeline["schedule_next"] = np.where(
        episode.next_obs[:, index.other["comfort_mode_now"]] >= 0.5, "comfort", "eco"
    )
    timeline["period"] = np.select([now, soon], ["comfort", "eco_precomfort"], default="eco")
    timeline["outdoor_c"] = episode.obs[:, index.ahu_obs("outside_air_temperature_sensor")].mean(axis=1) - 273.15
    timeline["building_mean_c"] = temperature.mean(axis=1)
    timeline["building_mean_next_c"] = temperature_next.mean(axis=1)
    timeline["zone_min_next_c"] = temperature_next.min(axis=1)
    timeline["zone_max_next_c"] = temperature_next.max(axis=1)
    timeline["zones_outside_band_next"] = ((temperature_next < heating_next) | (temperature_next > cooling_next)).sum(axis=1)
    timeline["devices_commanded_on"] = sent.sum(axis=1)
    timeline["devices_reported_on_next"] = equipment_next.sum(axis=1)

    keys = ["policy", "step", "timestamp", "next_timestamp", "schedule", "period"]
    commands = timeline.loc[timeline.index.repeat(len(devices)), keys].reset_index(drop=True)
    commands["device"] = np.tile(devices, len(timeline))
    commands["command_before"] = before_command.ravel().astype(int)
    commands["command_sent"] = sent.ravel().astype(int)
    commands["supervisor_echo_next"] = supervisor_next.ravel().astype(int)
    commands["equipment_report_next"] = equipment_next.ravel().astype(int)
    commands["equipment_signal"] = np.tile(
        [f"ahs_ahu_{ahu}_supply_fan_run_command" for ahu in index.ahu_ids] + ["hws_run_status"], len(timeline)
    )
    commands["switch"] = np.select(
        [commands["command_sent"] > commands["command_before"],
         commands["command_sent"] < commands["command_before"]],
        ["start", "stop"], default="hold",
    )
    zones = timeline.loc[timeline.index.repeat(index.num_zones), keys].reset_index(drop=True)
    zones["zone"] = np.tile(index.zone_ids, len(timeline))
    zones["ahu"] = np.tile([index.ahu_of_zone[zone] for zone in index.zone_ids], len(timeline))
    zones["temperature_c"] = temperature.ravel()
    zones["temperature_next_c"] = temperature_next.ravel()
    zones["heating_setpoint_c"] = heating.ravel()
    zones["cooling_setpoint_c"] = cooling.ravel()
    zones["heating_setpoint_next_c"] = heating_next.ravel()
    zones["cooling_setpoint_next_c"] = cooling_next.ravel()
    return timeline, commands, zones


def compare_timelines(reference: pd.DataFrame, model: pd.DataFrame, ref_commands: pd.DataFrame,
                      model_commands: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align device states by step and classify teacher switch intervals."""
    key = ["step", "timestamp", "device"]
    status = ref_commands.merge(model_commands, on=key, suffixes=("_teacher", "_model"), validate="one_to_one")
    if len(status) != len(ref_commands) or len(status) != len(model_commands):
        raise ValueError("Device command timelines do not match.")
    status["mismatch"] = np.select(
        [status["command_sent_teacher"] > status["command_sent_model"],
         status["command_sent_teacher"] < status["command_sent_model"]],
        ["teacher_on_model_off", "teacher_off_model_on"], default="match",
    )
    by_step = status.assign(
        model_off=status["mismatch"].eq("teacher_on_model_off"),
        model_on=status["mismatch"].eq("teacher_off_model_on"),
    ).groupby("step")[["model_off", "model_on"]].any()
    columns = ["step", "occupied_zone_count", "occupied_zone_violations", "building_mean_next_c"]
    aligned = reference[["period", "timestamp", *columns]].merge(
        model[columns], on="step", suffixes=("_teacher", "_model"), validate="one_to_one"
    ).join(by_step, on="step")
    aligned["command_alignment"] = np.select(
        [aligned["model_off"] & aligned["model_on"], aligned["model_off"], aligned["model_on"]],
        ["both", "teacher_on_model_off", "teacher_off_model_on"], default="all_matched",
    )
    aligned["extra_occupied_violations"] = (
        aligned["occupied_zone_violations_model"] - aligned["occupied_zone_violations_teacher"]
    )
    return status, aligned


def switch_timing(status: pd.DataFrame, step_minutes: float) -> pd.DataFrame:
    """Time model transitions within the corresponding teacher state interval."""
    events = []
    for device, steps in status.groupby("device", sort=False):
        steps = steps.sort_values("step").reset_index(drop=True)
        target = steps["command_sent_teacher"].to_numpy()
        actual = steps["command_sent_model"].to_numpy()
        teacher_events = np.flatnonzero(steps["switch_teacher"].ne("hold"))
        model_events = steps["switch_model"].ne("hold").to_numpy()
        for j, start in enumerate(teacher_events):
            state = target[start]
            end = teacher_events[j + 1] if j + 1 < len(teacher_events) else len(steps)
            previous = teacher_events[j - 1] if j else 0
            matched = np.flatnonzero(actual[start:end] == state)
            model_step = None
            if not matched.size:
                outcome = "missed_start" if state else "stayed_on_through_off_interval"
            elif matched[0]:
                model_step = start + int(matched[0])
                outcome = "late_start" if state else "late_stop"
            elif model_events[start]:
                model_step = start
                outcome = "on_time"
            else:
                earlier = np.flatnonzero(model_events[previous:start] & (actual[previous:start] == state))
                if earlier.size:
                    model_step = previous + int(earlier[-1])
                    outcome = "early_start" if state else "early_stop"
                else:
                    outcome = "already_in_target_state"
            row = steps.iloc[start]
            events.append({
                "device": device, "teacher_switch": "start" if state else "stop",
                "teacher_step": row["step"], "teacher_timestamp": row["timestamp"],
                "period": row["period_teacher"], "outcome": outcome, "right_censored": end == len(steps),
                "model_timestamp": steps.iloc[model_step]["timestamp"] if model_step is not None else None,
                "delay_minutes": (model_step - start) * step_minutes if model_step is not None else np.nan,
                "steps_in_reference_state": end - start,
                "mismatch_steps_in_interval": int(np.count_nonzero(actual[start:end] != state)),
            })
    return pd.DataFrame(events, columns=[
        "device", "teacher_switch", "teacher_step", "teacher_timestamp", "period", "outcome",
        "right_censored", "model_timestamp", "delay_minutes", "steps_in_reference_state",
        "mismatch_steps_in_interval",
    ])


def mode_summary(timeline: pd.DataFrame, commands: pd.DataFrame, minutes: float) -> pd.DataFrame:
    """Summarize temperatures, comfort and command counts in each schedule period."""
    summary = timeline.groupby(["policy", "period"], sort=False).agg(
        steps=("step", "size"), outdoor_min_c=("outdoor_c", "min"), outdoor_max_c=("outdoor_c", "max"),
        building_avg_c=("building_mean_next_c", "mean"), zone_min_c=("zone_min_next_c", "min"),
        zone_max_c=("zone_max_next_c", "max"), occupied_zone_steps=("occupied_zone_count", "sum"),
        occupied_violations=("occupied_zone_violations", "sum"), electricity_kwh=("electricity_kwh", "sum"),
        gas_kwh=("gas_kwh", "sum"),
    )
    summary["hours"] = summary["steps"] * minutes / 60
    summary["occupied_violation_rate"] = summary["occupied_violations"] / summary["occupied_zone_steps"].replace(0, np.nan)
    totals = commands.assign(start=commands["switch"].eq("start"), stop=commands["switch"].eq("stop"))
    switches = totals.groupby(["policy", "period"])[["start", "stop"]].sum()
    return summary.join(switches).reset_index()


def device_mode_summary(commands: pd.DataFrame, minutes: float) -> pd.DataFrame:
    """Report how long each device was commanded on/off under each schedule."""
    counted = commands.assign(start=commands["switch"].eq("start"), stop=commands["switch"].eq("stop"))
    summary = counted.groupby(["policy", "period", "device"], sort=False).agg(
        steps=("step", "size"), on_steps=("command_sent", "sum"),
        starts=("start", "sum"), stops=("stop", "sum"),
    )
    summary["off_steps"] = summary["steps"] - summary["on_steps"]
    summary["on_hours"] = summary["on_steps"] * minutes / 60
    summary["off_hours"] = summary["off_steps"] * minutes / 60
    return summary.reset_index()


def plot_diagnostics(reference: pd.DataFrame, model: pd.DataFrame, commands: pd.DataFrame, destination: Path) -> None:
    """Plot the two actual rollouts on their shared simulator timestamps."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    times = pd.to_datetime(reference["timestamp"], format="ISO8601")
    ends = pd.to_datetime(reference["next_timestamp"], format="ISO8601")
    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, layout="constrained")
    colors = {"comfort": "#f9e5a0", "eco_precomfort": "#d9ebf8"}
    group = reference["period"].ne(reference["period"].shift()).cumsum()
    for _, block in reference.groupby(group):
        color = colors.get(block["period"].iloc[0])
        if color:
            for axis in axes:
                axis.axvspan(times.iloc[block.index[0]], ends.iloc[block.index[-1]], color=color, alpha=.45, lw=0)

    for timeline, color, label in ((reference, "tab:blue", "Teacher"), (model, "tab:orange", "BC")):
        axes[0].plot(ends, timeline["building_mean_next_c"], label=f"{label} indoor mean", color=color)
        rate = timeline["occupied_zone_violations"] / timeline["occupied_zone_count"].replace(0, np.nan)
        axes[2].plot(times, rate * 100, label=label, color=color, alpha=.85)
    axes[0].plot(times, reference["outdoor_c"], label="Outdoor", color="0.35", linestyle="--", alpha=.65)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles=handles + [Patch(color=color, alpha=.45, label=period)
                                     for period, color in colors.items()], ncols=3)
    axes[0].set(ylabel="Temperature (°C)", title="Denver validation · schedule, temperature and recorded commands")

    devices = commands["device"].drop_duplicates().tolist()
    for row, device in enumerate(devices):
        offset = 2 * (len(devices) - row - 1)
        trace = commands.loc[commands["device"].eq(device)]
        for policy, color, bias, style in (("teacher", "tab:blue", -.12, "-"), ("model", "tab:orange", .12, "--")):
            state = trace[f"command_sent_{policy}"].to_numpy()
            axes[1].step([*times, ends.iloc[-1]], offset + np.r_[state, state[-1]] + bias,
                         where="post", color=color, linestyle=style, label=policy if row == 0 else None)
    axes[1].set_yticks(2 * np.arange(len(devices))[::-1] + .5, devices)
    axes[1].set_title("Sent commands · high = ON, low = OFF")
    axes[1].legend()
    axes[2].set(ylabel="Occupied zones outside band (%)", xlabel="Simulator timestamp")
    axes[2].legend()
    axes[2].tick_params(axis="x", labelrotation=20)
    fig.savefig(destination, dpi=135)
    plt.close(fig)


def run_diagnostics(repo: Path, pilot_manifest: Path, result_dir: Path) -> Path:
    """Replay a saved model with the exact validation episode used at evaluation."""
    configuration = json.loads((result_dir / "configuration.json").read_text(encoding="utf-8"))
    manifest = json.loads(pilot_manifest.read_text(encoding="utf-8"))
    validation = [row for row in manifest["episodes"] if row["split"] == "val"]
    if [row["episode_id"] for row in validation] != configuration["validation_episodes"]:
        raise ValueError("The model and pilot manifest refer to different validation episodes.")
    if len(validation) != 1 or manifest["teacher"] != configuration["teacher"]:
        raise ValueError("Choose a pilot with one validation scenario and the model's matching teacher.")
    row = validation[0]
    teacher = lab.load_episode((repo / row["checkpoint"]).parent)
    ctx = teacher.context
    if not lab.validate_episode(teacher)["eligible"] or ctx["policy"] != configuration["teacher"]:
        raise ValueError("The saved teacher trajectory is invalid or belongs to a different teacher.")
    path = repo / "smart_buildings" / "training_scenarios" / ctx["building"] / ctx["weather"] / "config.gin"
    weights = joblib.load(result_dir / "model.joblib")
    model = lab.generate_trajectory(path, "ridge_logistic_bc", len(teacher.steps), ctx["seed"],
                                    policy_factory=partial(lab.BehaviorCloningPolicy, model=weights))
    time_columns = ["timestamp", "next_timestamp"]
    if (not lab.validate_episode(model)["eligible"]
            or not teacher.steps[time_columns].equals(model.steps[time_columns])
            or not np.array_equal(teacher.obs[0], model.obs[0])):
        raise ValueError("The replay has a different reset observation, horizon or time grid.")

    teacher_time, teacher_commands, teacher_zones = trajectory_tables(teacher)
    model_time, model_commands, model_zones = trajectory_tables(model)
    status, alignment = compare_timelines(teacher_time, model_time, teacher_commands, model_commands)
    minutes = ctx["step_seconds"] / 60
    timing = switch_timing(status, minutes)
    timeline = pd.concat([teacher_time, model_time], ignore_index=True)
    commands = pd.concat([teacher_commands, model_commands], ignore_index=True)
    modes = mode_summary(timeline, commands, minutes)
    alignment_summary = alignment.groupby(["period", "command_alignment"], sort=False).agg(
        steps=("step", "size"),
        occupied_zone_steps_teacher=("occupied_zone_count_teacher", "sum"),
        occupied_zone_steps_model=("occupied_zone_count_model", "sum"),
        occupied_violations_teacher=("occupied_zone_violations_teacher", "sum"),
        occupied_violations_model=("occupied_zone_violations_model", "sum"),
        additional_violations=("extra_occupied_violations", "sum"),
    ).reset_index()

    output = result_dir / "closed_loop_diagnostics" / uuid4().hex[:12]
    output.mkdir(parents=True)
    tables = {
        "building_timeline": timeline, "device_commands": commands,
        "zone_temperatures": pd.concat([teacher_zones, model_zones], ignore_index=True),
        "device_state_comparison": status, "teacher_switch_timing": timing, "mode_summary": modes,
        "device_mode_summary": device_mode_summary(commands, minutes),
        "comfort_alignment_by_step": alignment, "comfort_alignment_summary": alignment_summary,
    }
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    lab.write_json(output / "manifest.json", {
        "building": ctx["building"], "weather": ctx["weather"], "seed": ctx["seed"], "steps": len(teacher.steps),
        "teacher_episode_id": ctx["episode_id"], "model_episode_id": model.context["episode_id"],
        "teacher_checkpoint": row["checkpoint"], "model_artifact": (result_dir / "model.joblib").relative_to(repo),
    })
    plot_diagnostics(teacher_time, model_time, status, output / "timeline.png")
    return output
