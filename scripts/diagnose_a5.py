"""Where does A5 still lose? Reward split by device and by occupancy.

Per step it reads the simulator's RewardInfo (blower, air-conditioning and pump
electricity, boiler gas) and converts each device's power into its exact share
of 0.2*energy + 0.2*carbon (the reward normalises cost and carbon per step by
the cost/carbon of the configured maximum rates at the same timestamp, so each
device's contribution is linear in its power). Also reports how often each AHU
runs, the mean outside temperature and the productivity term.

    PYTHONPATH=. python -u scripts/diagnose_a5.py --variant a5 --workers 6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEVICES = ("blower", "cooling", "pump", "gas")


def _rollout(variant: str, scenario: str, steps: int) -> dict[str, Any]:
    from smart_buildings import evaluate as ev
    from smart_buildings.baselines.a4_policy import A4_VARIANTS, A4Policy
    from smart_buildings.smart_control.utils import conversion_utils

    config_dir = ROOT / "smart_buildings" / "training_scenarios" / scenario
    env = ev.load_hybrid_environment(config_dir / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, config_dir)
    policy = A4Policy(meta, env.action_spec(), **A4_VARIANTS[variant])
    rf = env.reward_function
    e_model, g_model = rf._electricity_energy_cost, rf._natural_gas_energy_cost
    max_e, max_g = rf._max_electricity_rate, rf._max_natural_gas_rate

    t0 = time.time()
    tracker.reset()
    obs = tracker.last_obs
    rows = []
    for _ in range(steps):
        action = ev.validate_action(policy.get_action(obs), env.action_spec())
        obs, _, term, trunc, _ = tracker.step(action)
        info = env.building.reward_info
        start = conversion_utils.proto_to_pandas_timestamp(info.start_timestamp)
        end = conversion_utils.proto_to_pandas_timestamp(info.end_timestamp)
        blower = sum(a.blower_electrical_energy_rate for a in info.air_handler_reward_infos.values())
        cooling = sum(a.air_conditioning_electrical_energy_rate
                      for a in info.air_handler_reward_infos.values())
        pump = sum(b.pump_electrical_energy_rate for b in info.boiler_reward_infos.values())
        gas = sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())
        d_cost = e_model.cost(start, end, max_e) + g_model.cost(start, end, max_g)
        d_co2 = e_model.carbon(start, end, max_e) + g_model.carbon(start, end, max_g)
        w_e = 0.2 * (e_model.cost(start, end, 1.0) / d_cost + e_model.carbon(start, end, 1.0) / d_co2)
        w_g = 0.2 * (g_model.cost(start, end, 1.0) / d_cost + g_model.carbon(start, end, 1.0) / d_co2)
        rc = tracker.reward_components[-1]
        log = tracker.ahu_log[-1]
        rows.append((w_e * abs(blower), w_e * abs(cooling), w_e * abs(pump), w_g * abs(gas),
                     0.6 * rc["normalized_productivity_regret"], rc["total_occupancy"] > 0,
                     float(np.mean(log["ahu_run_cmds"])), log["outside_air"], start.hour,
                     abs(blower) / 1e3, abs(cooling) / 1e3, abs(gas) / 1e3))
        if term or trunc:
            break

    a = np.array(rows, dtype=np.float64)
    n = len(a)
    occ = a[:, 5] > 0.5
    reward = np.asarray(tracker.rewards, dtype=np.float64)

    def split(mask):
        out = {d: float(a[mask, i].sum() / n) for i, d in enumerate(DEVICES)}
        out["prod"] = float(-a[mask, 4].sum() / n)
        out["steps"] = int(mask.sum())
        return out

    hourly = {int(h): float(a[a[:, 8] == h, :4].sum(axis=1).mean()) for h in range(24)
              if (a[:, 8] == h).any()}
    return {
        "variant": variant, "scenario": scenario, "steps": n,
        "score": float(abs(reward.mean())),
        "occupied": split(occ), "empty": split(~occ),
        "ahu_run_frac": float(a[:, 6].mean()),
        "outside_c": float(a[:, 7].mean() - 273.15),
        "mean_kw": {"blower": float(a[:, 9].mean()), "cooling": float(a[:, 10].mean()),
                    "gas": float(a[:, 11].mean())},
        "hourly_energy_term": hourly,
        "seconds": time.time() - t0,
    }


def _run_one(variant, scenario, steps):
    try:
        return _rollout(variant, scenario, steps)
    except BaseException as exc:  # noqa: BLE001
        return {"variant": variant, "scenario": scenario, "error": repr(exc)}


def main() -> None:
    from run_ablation import DEV10  # same fixed subset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="a5")
    parser.add_argument("--scenarios", nargs="+", default=DEV10)
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=ROOT / "results/ablation/diagnose_a5.json")
    args = parser.parse_args()

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, args.variant, s, args.steps) for s in args.scenarios]
        for fut in as_completed(futs):
            r = fut.result()
            if "error" in r:
                print(f"FAILED {r['scenario']}: {r['error']}", flush=True)
                continue
            results.append(r)
            o, e = r["occupied"], r["empty"]
            fmt = lambda d: " ".join(f"{k}={d[k]:.4f}" for k in (*DEVICES, "prod"))  # noqa: E731
            print(f"{r['scenario']:<30} |r|={r['score']:.5f} run={r['ahu_run_frac']:.2f} "
                  f"Tout={r['outside_c']:.1f}C\n    occ[{fmt(o)}]\n  empty[{fmt(e)}] "
                  f"kW={r['mean_kw']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    tot = {d: np.mean([r["occupied"][d] + r["empty"][d] for r in results]) for d in (*DEVICES, "prod")}
    print("\nmean contribution to score:", {k: round(float(v), 5) for k, v in tot.items()})
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
