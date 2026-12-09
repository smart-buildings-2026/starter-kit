"""Black-box tuning of the A8 controller's continuous parameters.

(1+lambda)-ES with a 1/5-success step-size rule in a normalised [0, 1]^d space,
centred on the A8 variant. Every candidate is scored on the same short rollouts
(deterministic given the scenario), and the objective is the MEAN OF PER-SCENARIO
RATIOS candidate/baseline, so Fairbanks does not drown the other climates. All
evaluations are appended to a JSONL file; re-running resumes from it.

    PYTHONPATH=. python -u scripts/optimize_a8.py --generations 20 --workers 4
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
sys.path.insert(0, str(ROOT / "scripts"))

# name: (low, high, is_int)
SPACE = {
    "setback_k": (4.0, 14.0, False),
    "os_margin_h": (0.0, 1.0, False),
    "os_rate_init": (0.7, 3.0, False),
    "alpha_ahu": (0.05, 0.5, False),
    "alpha_zone": (0.1, 0.8, False),
    "kp": (0.3, 1.2, False),
    "ki": (0.01, 0.15, False),
    "comfort_margin_k": (0.05, 0.6, False),
    "heat_reheat_share": (0.3, 0.9, False),
    "water_reset_min_k": (315.0, 345.0, False),
    "setback_hi_max_k": (297.0, 299.5, False),
    "sat_cool_high_k": (288.0, 294.0, False),
    "sat_cool_low_k": (285.0, 289.0, False),
    "run_hold_steps": (1, 6, True),
    "pressure_up_pa": (50.0, 200.0, False),
    "pressure_down_pa": (10.0, 60.0, False),
}
TRAIN = [
    "building_train_1/fairbanks_1", "building_train_2/fairbanks_2",
    "building_train_2/denver_8", "building_train_7/atlanta_8",
    "building_train_1/phoenix_5", "building_train_5/singapore_4",
]


def base_kwargs() -> dict:
    from smart_buildings.baselines.a4_policy import A4_VARIANTS
    return dict(A4_VARIANTS["a8"])


def decode(x: np.ndarray) -> dict:
    kw = base_kwargs()
    for v, (name, (lo, hi, is_int)) in zip(x, SPACE.items()):
        val = lo + float(np.clip(v, 0.0, 1.0)) * (hi - lo)
        kw[name] = int(round(val)) if is_int else float(val)
    if kw["sat_cool_low_k"] >= kw["sat_cool_high_k"]:
        kw["sat_cool_low_k"] = kw["sat_cool_high_k"] - 0.5
    return kw


def encode_base() -> np.ndarray:
    kw = base_kwargs()
    defaults = {"setback_k": 8.0, "os_margin_h": 0.25, "os_rate_init": 1.5, "alpha_ahu": 1 / 6,
                "alpha_zone": 1 / 3, "kp": 0.6, "ki": 0.05, "comfort_margin_k": 0.3,
                "heat_reheat_share": 0.5, "water_reset_min_k": 330.0, "setback_hi_max_k": 298.0,
                "sat_cool_high_k": 291.0, "sat_cool_low_k": 286.0, "run_hold_steps": 3,
                "pressure_up_pa": 100.0, "pressure_down_pa": 25.0}
    return np.array([(kw.get(n, defaults[n]) - lo) / (hi - lo) for n, (lo, hi, _) in SPACE.items()])


def evaluate(cands: list[dict], scenarios: list[str], steps: int, workers: int,
             cache: dict) -> list[dict[str, float]]:
    from run_ablation import _run_one
    jobs = []
    for i, kw in enumerate(cands):
        spec = "a4json:" + json.dumps(kw, sort_keys=True)
        for sc in scenarios:
            if (spec, sc, steps) not in cache:
                jobs.append((i, spec, sc))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_one, spec, sc, steps): (spec, sc) for _, spec, sc in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            spec, sc = futs[fut]
            if "error" in r:
                print(f"  FAILED {sc}: {r['error'][:120]}", flush=True)
                continue
            cache[(spec, sc, steps)] = abs(r["mean_reward"])
    out = []
    for kw in cands:
        spec = "a4json:" + json.dumps(kw, sort_keys=True)
        out.append({sc: cache.get((spec, sc, steps)) for sc in scenarios})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--lam", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1152)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", type=Path, default=ROOT / "results/opt/opt_a8.jsonl")
    args = ap.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)

    cache: dict = {}
    history = []
    if args.log.exists():
        for line in args.log.read_text().splitlines():
            rec = json.loads(line)
            history.append(rec)
            for sc, v in rec["scores"].items():
                if v is not None:
                    cache[(rec["spec"], sc, rec["steps"])] = v
    rng = np.random.default_rng(args.seed + len(history))

    base = encode_base()
    base_scores = evaluate([decode(base)], TRAIN, args.steps, args.workers, cache)[0]
    base_vals = np.array([base_scores[s] for s in TRAIN])
    print("baseline a8:", {s.split('/')[1]: round(v, 5) for s, v in base_scores.items()},
          f"mean {base_vals.mean():.5f}", flush=True)

    def objective(scores: dict) -> float:
        if any(scores[s] is None for s in TRAIN):
            return float("inf")
        return float(np.mean([scores[s] / b for s, b in zip(TRAIN, base_vals)]))

    best_x, best_f = base.copy(), 1.0
    for rec in history:  # resume: best seen so far
        f = objective(rec["scores"])
        if f < best_f:
            best_f, best_x = f, np.array(rec["x"])
    sigma = args.sigma
    for gen in range(args.generations):
        t0 = time.time()
        cands_x = []
        for _ in range(args.lam):
            mask = rng.random(len(base)) < 0.5
            cands_x.append(np.clip(best_x + sigma * rng.standard_normal(len(base)) * mask, 0, 1))
        cands = [decode(x) for x in cands_x]
        res = evaluate(cands, TRAIN, args.steps, args.workers, cache)
        fs = [objective(r) for r in res]
        for x, kw, r, f in zip(cands_x, cands, res, fs):
            rec = {"gen": gen, "x": x.tolist(), "kw": kw, "spec": "a4json:" + json.dumps(kw, sort_keys=True),
                   "steps": args.steps, "scores": r, "f": f}
            with args.log.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
        i = int(np.argmin(fs))
        improved = fs[i] < best_f - 1e-4
        if improved:
            best_f, best_x = fs[i], cands_x[i]
        sigma = float(np.clip(sigma * (1.25 if improved else 0.85), 0.03, 0.4))
        print(f"gen {gen:2d} best_f {best_f:.4f} (cand {min(fs):.4f}) sigma {sigma:.3f} "
              f"{'IMPROVED' if improved else ''} {time.time() - t0:.0f}s", flush=True)
        (args.log.parent / "opt_a8_best.json").write_text(json.dumps(
            {"f": best_f, "kw": decode(best_x), "x": best_x.tolist()}, indent=2))


if __name__ == "__main__":
    main()
