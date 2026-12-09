"""Where does the remaining loss come from? Reward breakdown + probe policies.

For each (policy, scenario) the rollout records, per step, the reward terms and
splits them by occupancy (anyone in the building vs empty) and by fuel
(electricity vs natural gas). Probe policies override parts of the A1-like
A3 action to measure how much each actuator group costs:

    off            everything off (energy floor, comfort ceiling)
    a1             A3 a1_like (reference, ~= A1 on Kaggle)
    a1_minpress    a1, AHU static-pressure setpoints pinned to minimum
    a1_minwater    a1, hot-water temperature/pressure pinned to minimum
    a1_nightoff    a1, but all off whenever the building is empty and the
                   comfort schedule is off

    PYTHONPATH=. python scripts/diagnose_energy.py --workers 5 \
        --out results/ablation/diagnose.json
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

SCENARIOS = [
    "building_train_1/fairbanks_1", "building_train_8/phoenix_4",
    "building_train_5/singapore_4", "building_train_2/denver_8",
    "building_train_7/atlanta_8",
]
PROBES = ["off", "a1", "a1_minpress", "a1_minwater", "a1_nightoff"]


class ProbePolicy:
    """Wraps A3 a1_like and overrides actuator groups."""

    def __init__(self, meta, spec, probe: str):
        from smart_buildings.baselines.a3_policy import A3Policy, A3_VARIANTS
        self.probe = probe
        self.inner = A3Policy(meta, spec, **A3_VARIANTS["a1_like"])
        n_ahu = len(meta["temp_indices"])
        press = list(meta["pressure_indices"])
        self.ahu_pressure = press[:n_ahu]
        self.water = list(meta["water_indices"]) + press[n_ahu:]
        fields = list(meta["observation_field_names"])
        self.occ_idx = fields.index("num_occupants") if "num_occupants" in fields else None
        self.now_idx = fields.index("comfort_mode_now") if "comfort_mode_now" in fields else None
        self.n_cont = int(meta["n_continuous_action"])
        self.n_disc = int(meta["n_discrete_action"])
        self.off_steps = 0

    def _off(self):
        return {"continuous_action": -np.ones(self.n_cont, dtype=np.float32),
                "discrete_action": np.zeros(self.n_disc, dtype=np.int32)}

    def get_action(self, obs):
        if self.probe == "off":
            return self._off()
        action = self.inner.get_action(obs)  # keep inner filter state advancing
        cont = action["continuous_action"].copy()
        if self.probe == "a1_minpress":
            cont[self.ahu_pressure] = -1.0
        elif self.probe == "a1_minwater":
            cont[self.water] = -1.0
        elif self.probe == "a1_nightoff":
            empty = self.occ_idx is not None and float(obs[self.occ_idx]) <= 0.005
            sched_off = self.now_idx is not None and float(obs[self.now_idx]) < 0.5
            if empty and sched_off:
                self.off_steps += 1
                return self._off()
        return {"continuous_action": cont, "discrete_action": action["discrete_action"]}

    def stats(self):
        return {"off_steps": self.off_steps}


def _rollout(probe: str, scenario: str, steps: int) -> dict[str, Any]:
    from smart_buildings import evaluate as ev

    config_dir = ROOT / "smart_buildings" / "training_scenarios" / scenario
    env = ev.load_hybrid_environment(config_dir / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, config_dir)
    policy = ProbePolicy(meta, env.action_spec(), probe)

    t0 = time.time()
    tracker.reset()
    obs = tracker.last_obs
    for _ in range(steps):
        action = ev.validate_action(policy.get_action(obs), env.action_spec())
        obs, _, term, trunc, _ = tracker.step(action)
        if term or trunc:
            break

    rc = tracker.reward_components
    n = len(rc)
    occ = np.array([c["total_occupancy"] > 0 for c in rc])
    prod = np.array([c["normalized_productivity_regret"] for c in rc])
    en = np.array([c["normalized_energy_cost"] for c in rc])
    co2 = np.array([c["normalized_carbon_emission"] for c in rc])
    elec = np.array([c["electricity_energy_cost"] for c in rc])
    gas = np.array([c["natural_gas_energy_cost"] for c in rc])
    reward = np.array(tracker.rewards, dtype=np.float64)
    zt = np.array(tracker.zone_temps, dtype=np.float64)
    outside = np.array([a["outside_air"] for a in tracker.ahu_log])

    def share(mask):  # contribution of masked steps to the episode mean
        return {
            "reward": float(reward[mask].sum() / n),
            "prod_term": float(0.6 * prod[mask].sum() / n),
            "energy_term": float(-0.2 * en[mask].sum() / n),
            "carbon_term": float(-0.2 * co2[mask].sum() / n),
            "steps": int(mask.sum()),
        }

    return {
        "policy": probe, "scenario": scenario, "steps": n,
        "mean_reward": float(reward.mean()),
        "occupied": share(occ), "empty": share(~occ),
        "elec_share_of_cost": float(elec.sum() / max(elec.sum() + gas.sum(), 1e-12)),
        "zone_temp_c": [float(zt.min() - 273.15), float(zt.mean() - 273.15), float(zt.max() - 273.15)],
        "outside_c": [float(outside.min() - 273.15), float(outside.mean() - 273.15), float(outside.max() - 273.15)],
        "policy_stats": policy.stats(),
        "seconds": time.time() - t0,
    }


def _run_one(probe, scenario, steps):
    try:
        return _rollout(probe, scenario, steps)
    except BaseException as exc:  # noqa: BLE001
        return {"policy": probe, "scenario": scenario, "error": repr(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", nargs="+", default=PROBES)
    parser.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "results/ablation/diagnose.json")
    args = parser.parse_args()

    jobs = [(p, s) for p in args.probes for s in args.scenarios]
    print(f"{len(jobs)} jobs, {args.steps} steps each", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run_one, p, s, args.steps): (p, s) for p, s in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            if "error" in r:
                print(f"FAILED {r['policy']} {r['scenario']}: {r['error']}", flush=True)
                continue
            results.append(r)
            o, e = r["occupied"], r["empty"]
            print(f"{r['policy']:>12} {r['scenario']:<30} |r|={abs(r['mean_reward']):.4f} "
                  f"occ[r={o['reward']:.4f} prod={o['prod_term']:.4f} en={o['energy_term']:.4f} "
                  f"co2={o['carbon_term']:.4f}] empty[r={e['reward']:.4f} en={e['energy_term']:.4f} "
                  f"co2={e['carbon_term']:.4f}] elec={r['elec_share_of_cost']:.2f} "
                  f"T={r['zone_temp_c'][0]:.1f}/{r['zone_temp_c'][2]:.1f}C", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print("\nscore by probe (mean |mean reward|):")
    by = {}
    for r in results:
        by.setdefault(r["policy"], []).append(abs(r["mean_reward"]))
    for p, v in sorted(by.items(), key=lambda kv: np.mean(kv[1])):
        print(f"{p:>12} {np.mean(v):.5f} n={len(v)}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
