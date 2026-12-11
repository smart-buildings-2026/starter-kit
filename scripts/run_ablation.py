"""Paired ablation runner: many policies x many scenarios, in parallel.

Computes the leaderboard metric locally (mean over scenarios of
|mean per-step reward|; lower is better) plus the reward breakdown
(productivity regret / energy / carbon) for every policy, on exactly the same
scenarios and horizon, so differences are paired.

Example (1 week per scenario, all 30 shipped scenarios, 15 processes):

    PYTHONPATH=. python scripts/run_ablation.py \
        --policies a4:a8 hbd:default hbd:no_prune --scenarios dev10 \
        --steps 2016 --workers 10 --out results/ablation/hbd_dev10.json

Full-length (8640 steps) runs are comparable with ``baseline_returns.json``
and, empirically, with Kaggle (PID: local 0.06736 vs Kaggle 0.06753).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_DIR = ROOT / "smart_buildings" / "training_scenarios"


def _policy_factory(spec: str):
    """Return (class, kwargs) for a policy spec. Imports lazily per process."""
    if spec == "pid":
        from smart_buildings.baselines.pid import PIDPolicy
        return PIDPolicy, {}
    if spec == "pid_water":
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
        return PIDWaterResetPolicy, {}
    if spec == "a1":
        from smart_buildings.baselines.supervisory_pid import SupervisoryPIDPolicy
        return SupervisoryPIDPolicy, {}
    if spec == "a2":
        from smart_buildings.baselines.a2_policy import A2Policy
        return A2Policy, {}
    if spec == "transfer":
        from smart_buildings.baselines.transfer_policy import TransferPolicy
        return TransferPolicy, {}
    if spec.startswith("hbdjson:"):
        # hbdjson:{"kwarg": value, ...}: arbitrary HybridHBDPolicy kwargs (optimizer).
        from smart_buildings.baselines.hbd_policy import HybridHBDPolicy
        return HybridHBDPolicy, json.loads(spec.split(":", 1)[1])
    if spec.startswith("hbd"):
        # hbd or hbd:VARIANT, see HBD_VARIANTS in hbd_policy.py.
        from smart_buildings.baselines.hbd_policy import HBD_VARIANTS, HybridHBDPolicy
        variant = spec.split(":", 1)[1] if ":" in spec else "default"
        return HybridHBDPolicy, dict(HBD_VARIANTS[variant])
    if spec.startswith("a4json:"):
        # a4json:{"kwarg": value, ...}: arbitrary A4Policy kwargs (optimizer).
        from smart_buildings.baselines.a4_policy import A4Policy
        return A4Policy, json.loads(spec.split(":", 1)[1])
    if spec.startswith("a4"):
        # a4 or a4:VARIANT, see A4_VARIANTS in a4_policy.py.
        from smart_buildings.baselines.a4_policy import A4Policy, A4_VARIANTS
        variant = spec.split(":", 1)[1] if ":" in spec else "default"
        return A4Policy, dict(A4_VARIANTS[variant])
    if spec.startswith("a3"):
        # a3 or a3:VARIANT, see A3_VARIANTS in a3_policy.py.
        from smart_buildings.baselines.a3_policy import A3Policy, A3_VARIANTS
        variant = spec.split(":", 1)[1] if ":" in spec else "default"
        return A3Policy, dict(A3_VARIANTS[variant])
    raise KeyError(f"Unknown policy spec {spec!r}")


def _run_one(spec: str, scenario: str, steps: int) -> dict[str, Any]:
    """Worker entry point; never raises (some library errors do not pickle)."""
    try:
        return _rollout(spec, scenario, steps)
    except BaseException as exc:  # noqa: BLE001
        return {"policy": spec, "scenario": scenario, "error": repr(exc)}


def _rollout(spec: str, scenario: str, steps: int) -> dict[str, Any]:
    import sys
    sys.path.insert(0, str(ROOT))
    from smart_buildings import evaluate as ev

    config_dir = SCENARIOS_DIR / scenario
    env = ev.load_hybrid_environment(config_dir / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0  # same as evaluate.py
    meta = ev.create_building_meta_data(env, config_dir)
    cls, kwargs = _policy_factory(spec)
    policy = cls(meta, env.action_spec(), **kwargs)

    t0 = time.time()
    tracker.reset()
    obs = tracker.last_obs
    for _ in range(steps):
        action = ev.validate_action(policy.get_action(obs), env.action_spec())
        obs, _, terminated, truncated, _ = tracker.step(action)
        if terminated or truncated:
            break

    rewards = np.asarray(tracker.rewards, dtype=np.float64)
    comps = tracker.reward_components or []

    def comp_mean(key: str) -> float:
        return float(np.mean([c.get(key, 0.0) for c in comps])) if comps else 0.0

    result = {
        "policy": spec,
        "scenario": scenario,
        "steps": int(len(rewards)),
        "mean_reward": float(rewards.mean()) if len(rewards) else 0.0,
        "productivity_regret": comp_mean("normalized_productivity_regret"),
        "energy_cost": comp_mean("normalized_energy_cost"),
        "carbon": comp_mean("normalized_carbon_emission"),
        "seconds": time.time() - t0,
    }
    stats = getattr(policy, "stats", None)
    if callable(stats):
        result["policy_stats"] = stats()
    return result


# Fixed development subset: the five worst PID scenarios in baseline_returns.json
# (they dominate the mean) plus one more per climate. Chosen before any A3
# result was seen; do not re-pick it from A3 outcomes.
DEV10 = [
    "building_train_8/phoenix_4", "building_train_5/singapore_4",
    "building_train_1/phoenix_5", "building_train_1/fairbanks_1",
    "building_train_8/singapore_7", "building_train_2/denver_8",
    "building_train_7/atlanta_8", "building_train_7/fairbanks_7",
    "building_train_2/phoenix_6", "building_train_2/singapore_1",
]


def list_scenarios(patterns: list[str] | None) -> list[str]:
    if patterns == ["dev10"]:
        return list(DEV10)
    found = sorted(
        f"{p.parent.parent.name}/{p.parent.name}"
        for p in SCENARIOS_DIR.glob("*/*/config.gin")
    )
    if not patterns:
        return found
    return [s for s in found if any(pat in s for pat in patterns)]


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_policy.setdefault(r["policy"], []).append(r)
    summary = {}
    for policy, rows in by_policy.items():
        rows.sort(key=lambda r: r["scenario"])
        summary[policy] = {
            "score": float(np.mean([abs(r["mean_reward"]) for r in rows])),
            "productivity_regret": float(np.mean([r["productivity_regret"] for r in rows])),
            "energy_cost": float(np.mean([r["energy_cost"] for r in rows])),
            "carbon": float(np.mean([r["carbon"] for r in rows])),
            "seconds": float(np.mean([r["seconds"] for r in rows])),
            "n": len(rows),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", nargs="+", required=True)
    parser.add_argument("--scenarios", nargs="*", default=None,
                        help="substring filters, e.g. phoenix building_train_8; "
                             "'dev10' = the fixed 10-scenario development subset")
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "results/ablation/run.json")
    args = parser.parse_args()

    scenarios = list_scenarios(args.scenarios)
    jobs = [(p, s) for p in args.policies for s in scenarios]
    print(f"{len(jobs)} jobs ({len(args.policies)} policies x {len(scenarios)} scenarios), "
          f"{args.steps} steps each")

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_one, p, s, args.steps): (p, s) for p, s in jobs}
        for fut in as_completed(futures):
            p, s = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:  # keep the batch alive, report the failure
                print(f"FAILED {p} {s}: {exc!r}")
                continue
            if "error" in r:
                print(f"FAILED {p} {s}: {r['error']}")
                continue
            results.append(r)
            extra = ""
            pstats = r.get("policy_stats") or {}
            if "avg_grid_points" in pstats:
                extra = (
                    f" grid={pstats['avg_grid_points']:.0f}/360"
                    f" rel={pstats.get('released_zone_steps', 0)}"
                )
            print(f"{p:>22} {s:<32} |r|={abs(r['mean_reward']):.5f} "
                  f"prod={r['productivity_regret']:.4f} en={r['energy_cost']:.4f} "
                  f"co2={r['carbon']:.4f} ({r['seconds']:.0f}s){extra}", flush=True)

    summary = summarize(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"steps": args.steps, "summary": summary,
                                    "results": results}, indent=2))
    print("\nscore = mean |mean reward| (lower is better)")
    for policy, s in sorted(summary.items(), key=lambda kv: kv[1]["score"]):
        print(f"{policy:>22}  score={s['score']:.5f}  prod={s['productivity_regret']:.4f} "
              f"energy={s['energy_cost']:.4f} carbon={s['carbon']:.4f}  "
              f"avg={s['seconds']:.0f}s  n={s['n']}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()