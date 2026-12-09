"""Direction B feasibility: can a per-zone thermal model predict the building?

1. Rolls out A3 ``a1_like`` and logs, per step and per zone: zone temperature,
   damper and reheat command, the zone's AHU supply-air temperature and run
   command, outside temperature, total occupancy and the comfort schedule.
2. Fits, per zone, a first-order model by least squares on the first 70 % of
   the steps:

       T[t+1] - T[t] = a (T_out - T) + b d (T_sa - T) + c r + e d + f run + g occ + h

   (d = damper 0..1, r = reheat 0..1) and reports on the last 30 %: one-step
   RMSE and open-loop 12-step (1 h) RMSE versus persistence.
3. Reports which zones leave the comfort band while occupied, by how much,
   and what their actuators were doing at the time (saturated or not).

    PYTHONPATH=. python scripts/sysid_probe.py --scenarios building_train_2/denver_8
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "results" / "sysid"


def collect(scenario: str, steps: int) -> Path:
    from smart_buildings import evaluate as ev
    from smart_buildings.baselines.a3_policy import A3Policy, A3_VARIANTS

    config_dir = ROOT / "smart_buildings" / "training_scenarios" / scenario
    env = ev.load_hybrid_environment(config_dir / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, config_dir)
    policy = A3Policy(meta, env.action_spec(), **A3_VARIANTS["a1_like"])
    pid = policy.inner

    zones = []  # (ahu_index, obs_idx, damper_idx, reheat_idx)
    for i, ctrl in enumerate(pid.ahu_controllers):
        for _, obs_idx, acts in ctrl["zones"]:
            zones.append((i, obs_idx,
                          acts.get("supply_air_damper_percentage_command", -1),
                          acts.get("reheat_valve_percentage_command", -1)))
    run_idx = [c["run_discrete_idx"] for c in pid.ahu_controllers]
    fields = list(meta["observation_field_names"])
    now_idx = fields.index("comfort_mode_now") if "comfort_mode_now" in fields else None

    T, D, R, TSA, RUN, TOUT, OCC, NOW = ([] for _ in range(8))
    tracker.reset()
    obs = tracker.last_obs
    for _ in range(steps):
        action = ev.validate_action(policy.get_action(obs), env.action_spec())
        cont = np.asarray(action["continuous_action"], dtype=np.float64)
        disc = np.asarray(action["discrete_action"])
        T.append([pid._denormalize_zone_temp(obs[o]) for _, o, _, _ in zones])
        D.append([(cont[d] + 1) / 2 if d >= 0 else 0.0 for _, _, d, _ in zones])
        R.append([(cont[r] + 1) / 2 if r >= 0 else 0.0 for _, _, _, r in zones])
        NOW.append(float(obs[now_idx]) if now_idx is not None else np.nan)
        obs, _, term, trunc, _ = tracker.step(action)
        log = tracker.ahu_log[-1]
        sa = log["ahu_supply_temps"]
        TSA.append([sa[a] if a < len(sa) else np.nan for a, _, _, _ in zones])
        RUN.append([float(disc[run_idx[a]]) for a, _, _, _ in zones])
        TOUT.append(log["outside_air"])
        OCC.append(tracker.reward_components[-1]["total_occupancy"])
        if term or trunc:
            break
    # Temperature after the last action, so T has one more row than inputs.
    T.append([pid._denormalize_zone_temp(obs[o]) for _, o, _, _ in zones])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / (scenario.replace("/", "__") + ".npz")
    np.savez_compressed(
        path, T=np.array(T), D=np.array(D), R=np.array(R), TSA=np.array(TSA),
        RUN=np.array(RUN), TOUT=np.array(TOUT), OCC=np.array(OCC), NOW=np.array(NOW),
        comfort=np.array(meta["comfort_temp_window"], dtype=np.float64),
        ahu=np.array([a for a, _, _, _ in zones]),
    )
    return path


def _features(T, D, R, TSA, RUN, TOUT, OCC, z, t):
    tz = T[t, z]
    occ = OCC[t] / (np.max(OCC) + 1e-9)
    return np.array([TOUT[t] - tz, D[t, z] * (TSA[t, z] - tz), R[t, z], D[t, z],
                     RUN[t, z], occ, 1.0])


def analyse(path: Path, horizon: int = 12) -> dict:
    d = np.load(path)
    T, D, R, TSA, RUN, TOUT, OCC, NOW = (d[k] for k in
                                          ("T", "D", "R", "TSA", "RUN", "TOUT", "OCC", "NOW"))
    TSA = np.where(np.isfinite(TSA), TSA, T[:-1])
    n, nz = D.shape
    split = int(0.7 * n)
    low, high = d["comfort"]

    one_step, one_step_persist, multi, multi_persist = [], [], [], []
    for z in range(nz):
        X = np.stack([_features(T, D, R, TSA, RUN, TOUT, OCC, z, t) for t in range(n)])
        y = T[1:, z] - T[:-1, z]
        theta, *_ = np.linalg.lstsq(X[:split], y[:split], rcond=None)
        pred = X[split:] @ theta
        one_step.append(np.sqrt(np.mean((pred - y[split:]) ** 2)))
        one_step_persist.append(np.sqrt(np.mean(y[split:] ** 2)))
        errs, perrs = [], []
        for t0 in range(split, n - horizon, horizon):
            tz = T[t0, z]
            for k in range(horizon):
                t = t0 + k
                x = np.array([TOUT[t] - tz, D[t, z] * (TSA[t, z] - tz), R[t, z], D[t, z],
                              RUN[t, z], OCC[t] / (np.max(OCC) + 1e-9), 1.0])
                tz = tz + x @ theta
            errs.append(tz - T[t0 + horizon, z])
            perrs.append(T[t0, z] - T[t0 + horizon, z])
        multi.append(np.sqrt(np.mean(np.square(errs))))
        multi_persist.append(np.sqrt(np.mean(np.square(perrs))))

    occupied = OCC > 0
    if not occupied.any():
        occupied = np.ones_like(occupied)  # short smoke runs: fall back to all steps
    Tz = T[:-1][occupied]
    below = np.clip(low - Tz, 0, None)
    above = np.clip(Tz - high, 0, None)
    out = (below + above) > 0
    per_zone_out = out.mean(axis=0)
    worst = np.argsort(-per_zone_out)[:8]
    Dz, Rz = D[occupied], R[occupied]
    worst_info = [
        {"zone": int(z), "ahu": int(d["ahu"][z]), "frac_out": float(per_zone_out[z]),
         "mean_below_k": float(below[:, z][below[:, z] > 0].mean()) if (below[:, z] > 0).any() else 0.0,
         "mean_above_k": float(above[:, z][above[:, z] > 0].mean()) if (above[:, z] > 0).any() else 0.0,
         "damper_when_out": float(Dz[out[:, z], z].mean()) if out[:, z].any() else None,
         "reheat_when_out": float(Rz[out[:, z], z].mean()) if out[:, z].any() else None}
        for z in worst
    ]
    return {
        "scenario": path.stem, "zones": nz, "steps": n,
        "rmse_1step_k": float(np.median(one_step)),
        "rmse_1step_persist_k": float(np.median(one_step_persist)),
        "rmse_1h_k_median": float(np.median(multi)), "rmse_1h_k_p90": float(np.percentile(multi, 90)),
        "rmse_1h_persist_k": float(np.median(multi_persist)),
        "occupied_steps": int(occupied.sum()),
        "frac_zone_steps_out_of_band": float(out.mean()),
        "zones_out_over_20pct": int((per_zone_out > 0.2).sum()),
        "worst_zones": worst_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=[
        "building_train_2/denver_8", "building_train_1/fairbanks_1", "building_train_8/phoenix_4"])
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()

    if args.analyse_only:
        paths = [OUT_DIR / (s.replace("/", "__") + ".npz") for s in args.scenarios]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            paths = list(pool.map(collect, args.scenarios, [args.steps] * len(args.scenarios)))
    reports = [analyse(p) for p in paths]
    for r in reports:
        print(json.dumps(r, indent=1))
    (OUT_DIR / "report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
