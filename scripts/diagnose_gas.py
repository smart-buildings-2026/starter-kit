"""Where does the boiler gas go? Split per step for one A4 variant.

Per VAV the coil heat is split at the zone temperature:
  * temper: heating the supply air (>= 30 % outside air) from the AHU supply
    temperature up to the zone temperature, i.e. heat that only cancels the cold
    air the box must deliver anyway (the simulator floors every damper at 10 %);
  * net: heating above the zone temperature, i.e. heat the zone actually gains.
Both are further split by whether the zone is in the heating band edge (valve
open for heat) and whether the building is occupied. Tank standing loss comes
from the hot-water system's dissipation model.

    PYTHONPATH=. python -u scripts/diagnose_gas.py --variant a6b --workers 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
AIR_RHO, AIR_CP = 1.2, 1006.0
FAIRBANKS = ["building_train_1/fairbanks_1", "building_train_2/fairbanks_2",
             "building_train_4/fairbanks_4"]


def _rollout(variant: str, scenario: str, steps: int) -> dict:
    from smart_buildings import evaluate as ev
    from smart_buildings.baselines.a4_policy import A4_VARIANTS, A4Policy

    config_dir = ROOT / "smart_buildings" / "training_scenarios" / scenario
    env = ev.load_hybrid_environment(config_dir / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, config_dir)
    policy = A4Policy(meta, env.action_spec(), **A4_VARIANTS[variant])
    from smart_buildings.smart_control.simulator import vav as vav_mod

    sim = env.building.simulator
    hvac = sim.hvac
    hws = hvac.hot_water_system
    # Record every coil computation exactly when the simulator makes it (gas is
    # billed from these: burner = coil draw + tank loss + tank charging).
    calls = []
    orig = vav_mod.Vav.compute_reheat_energy_rate

    def wrapped(self, supply_air_temp, input_water_temp):
        q = orig(self, supply_air_temp, input_water_temp)
        calls.append((q, supply_air_temp, self.flow_rate_demand, self.zone_air_temperature,
                      self.reheat_valve_setting))
        return q

    vav_mod.Vav.compute_reheat_energy_rate = wrapped

    t0 = time.time()
    tracker.reset()
    obs = tracker.last_obs
    keys = ("temper", "net", "tank", "gas")
    acc = {occ: {k: 0.0 for k in keys} for occ in ("occupied", "empty")}
    heat_zone_steps = zone_steps = 0
    t_out_sum = mixed_sum = n = 0
    for _ in range(steps):
        action = ev.validate_action(policy.get_action(obs), env.action_spec())
        calls.clear()
        obs, _, term, trunc, _ = tracker.step(action)
        rc = tracker.reward_components[-1]
        occ = "occupied" if rc["total_occupancy"] > 0 else "empty"
        t_water = hws.supply_water_temperature_sensor
        temper = net = 0.0
        for q, t_sup, flow, t_zone, valve in calls:
            if q <= 0:
                continue
            cap = AIR_RHO * AIR_CP * flow * max(0.0, t_zone - t_sup)
            temper += min(q, cap)
            net += max(0.0, q - cap)
            zone_steps += 1
            heat_zone_steps += valve > 0.05
        t_out = sim.weather_controller.get_current_temp(sim.current_timestamp)
        tank = hws.compute_thermal_dissipation_rate(t_water, t_out)
        info = env.building.reward_info
        gas = sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())
        for k, v in zip(keys, (temper, net, tank, abs(gas))):
            acc[occ][k] += v / 1e3
        t_out_sum += t_out
        n += 1
        if term or trunc:
            break
    for occ in acc:
        for k in keys:
            acc[occ][k] /= max(n, 1)  # mean kW over all steps
    reward = np.asarray(tracker.rewards, dtype=np.float64)
    return {"variant": variant, "scenario": scenario, "steps": n,
            "score": float(abs(reward.mean())), "mean_kw": acc,
            "outside_c": t_out_sum / max(n, 1) - 273.15,
            "heating_zone_share": heat_zone_steps / max(zone_steps, 1),
            "seconds": time.time() - t0}


def _run_one(variant, scenario, steps):
    try:
        return _rollout(variant, scenario, steps)
    except BaseException as exc:  # noqa: BLE001
        return {"variant": variant, "scenario": scenario, "error": repr(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="a6b")
    parser.add_argument("--scenarios", nargs="+", default=FAIRBANKS)
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "results/ablation/diagnose_gas.json")
    args = parser.parse_args()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, args.variant, s, args.steps) for s in args.scenarios]
        for fut in as_completed(futs):
            r = fut.result()
            print(json.dumps(r, indent=1), flush=True)
            results.append(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
