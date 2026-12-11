"""Tối ưu hóa tự động bằng Optuna cho 2 nhánh khí hậu `cold` và `hot` của HybridHBDPolicy.

Tận dụng trực tiếp worker `_run_one` của `scripts/run_ablation.py` (cú pháp `hbdjson:{...}`)
để đảm bảo hàm mục tiêu khớp 100% với thước đo leaderboard (`mean(|mean_reward|)`, thấp hơn là tốt hơn).

Yêu cầu cài đặt (1 lần trong .venv):
    .\.venv\Scripts\python.exe -m pip install optuna

Ví dụ chạy trên PowerShell (Windows):
    $env:PYTHONPATH = "."
    # 1) Tối ưu nhanh nhánh hot (3 kịch bản nóng, 1008 bước = 3.5 ngày, 20 trials):
    .\.venv\Scripts\python.exe scripts/tune_hbd_optuna.py --regime hot --steps 1008 --trials 20 --workers 6

    # 2) Tối ưu nhánh cold (tự bật tinh chỉnh ngưỡng cold_threshold_c để bao phủ cả kịch bản lạnh vừa):
    .\.venv\Scripts\python.exe scripts/tune_hbd_optuna.py --regime cold --steps 1008 --trials 20 --workers 6 --tune-threshold

    # 3) Tối ưu lần lượt cả 2 nhánh và xuất 1 tệp best_regimes.json duy nhất:
    .\.venv\Scripts\python.exe scripts/tune_hbd_optuna.py --regime both --steps 1008 --trials 20 --workers 6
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_ablation import _run_one, list_scenarios
from smart_buildings.baselines.hbd_policy import DEFAULT_REGIMES

# Kịch bản mặc định cho từng vùng khí hậu (chọn từ tập DEV10 đã đối chứng):
# - Nhánh cold: fairbanks_1 là kịch bản mùa đông sâu (65% thời gian < -12 C).
#   Khi thêm denver_8 / fairbanks_7, nên bật --tune-threshold để Optuna điều chỉnh cold_threshold_c.
DEFAULT_COLD_SCENARIOS = [
    "building_train_1/fairbanks_1",
    "building_train_2/denver_8",
    "building_train_7/fairbanks_7",
]

# - Nhánh hot: cả 3 kịch bản đều đạt regime_hot_share = 1.0 (100% nằm trong nhánh hot).
DEFAULT_HOT_SCENARIOS = [
    "building_train_8/phoenix_4",
    "building_train_1/phoenix_5",
    "building_train_5/singapore_4",
]


def _suggest_regime_params(
    trial: Any,
    regime: str,
    tune_threshold: bool,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Không gian tìm kiếm Optuna cho nhánh `cold` hoặc `hot` (giữ LEAD_HOURS_PER_K = 0.0)."""
    extra_kwargs: dict[str, Any] = {}

    if regime == "cold":
        hw_active = trial.suggest_float("HOT_WATER_ACTIVE", 315.0, 336.0)
        hw_idle = trial.suggest_float("HOT_WATER_IDLE", 310.0, min(322.0, hw_active))
        lead_min = trial.suggest_float("LEAD_MIN_HOURS", 0.25, 0.85)
        params = {
            "COMFORT_W_PER_K": trial.suggest_float("COMFORT_W_PER_K", 12000.0, 45000.0, log=True),
            "ELECTRIC_WEIGHT": trial.suggest_float("ELECTRIC_WEIGHT", 0.80, 2.80),
            "HOT_WATER_ACTIVE": hw_active,
            "HOT_WATER_IDLE": hw_idle,
            "LEAD_BASE_HOURS": trial.suggest_float("LEAD_BASE_HOURS", 0.0, 0.45),
            "LEAD_HOURS_PER_K": 0.0,
            "LEAD_MIN_HOURS": lead_min,
            "LEAD_MAX_HOURS": trial.suggest_float("LEAD_MAX_HOURS", max(2.0, lead_min + 0.5), 4.5),
            "SETBACK_COLD": trial.suggest_float("SETBACK_COLD", 10.0, 18.0),
            "OCC_RELEASE_COLD": trial.suggest_float("OCC_RELEASE_COLD", 4.0, 12.0),
            "MARGIN_SIGMA": trial.suggest_float("MARGIN_SIGMA", 0.60, 2.00),
            "MAX_MARGIN": trial.suggest_float("MAX_MARGIN", 0.15, 0.55),
        }
        if tune_threshold:
            extra_kwargs["cold_threshold_c"] = trial.suggest_float("cold_threshold_c", -16.0, 8.0)
        return params, extra_kwargs

    if regime == "hot":
        hw_active = trial.suggest_float("HOT_WATER_ACTIVE", 310.0, 322.0)
        hw_idle = trial.suggest_float("HOT_WATER_IDLE", 310.0, min(316.0, hw_active))
        lead_min = trial.suggest_float("LEAD_MIN_HOURS", 0.25, 0.85)
        params = {
            "COMFORT_W_PER_K": trial.suggest_float("COMFORT_W_PER_K", 12000.0, 45000.0, log=True),
            "ELECTRIC_WEIGHT": trial.suggest_float("ELECTRIC_WEIGHT", 1.60, 4.00),
            "HOT_WATER_ACTIVE": hw_active,
            "HOT_WATER_IDLE": hw_idle,
            "LEAD_BASE_HOURS": trial.suggest_float("LEAD_BASE_HOURS", 0.0, 0.40),
            "LEAD_HOURS_PER_K": 0.0,
            "LEAD_MIN_HOURS": lead_min,
            "LEAD_MAX_HOURS": trial.suggest_float("LEAD_MAX_HOURS", max(1.5, lead_min + 0.5), 4.0),
            "SETBACK_WARM": trial.suggest_float("SETBACK_WARM", 8.0, 16.0),
            "OCC_RELEASE_WARM": trial.suggest_float("OCC_RELEASE_WARM", 6.0, 14.0),
            "MARGIN_SIGMA": trial.suggest_float("MARGIN_SIGMA", 0.60, 2.00),
            "MAX_MARGIN": trial.suggest_float("MAX_MARGIN", 0.15, 0.55),
        }
        if tune_threshold:
            extra_kwargs["hot_threshold_c"] = trial.suggest_float("hot_threshold_c", 16.0, 26.0)
        return params, extra_kwargs

    raise ValueError(f"Unsupported regime: {regime!r}")


def _baseline_enqueue_dict(regime: str, tune_threshold: bool) -> dict[str, float]:
    """Lấy đúng bộ tham số hiện tại trong DEFAULT_REGIMES làm trial #0 (anchor cho TPE)."""
    base = DEFAULT_REGIMES[regime]
    keys = [
        "COMFORT_W_PER_K",
        "ELECTRIC_WEIGHT",
        "HOT_WATER_ACTIVE",
        "HOT_WATER_IDLE",
        "LEAD_BASE_HOURS",
        "LEAD_MIN_HOURS",
        "LEAD_MAX_HOURS",
        "MARGIN_SIGMA",
        "MAX_MARGIN",
    ]
    if regime == "cold":
        keys += ["SETBACK_COLD", "OCC_RELEASE_COLD"]
    else:
        keys += ["SETBACK_WARM", "OCC_RELEASE_WARM"]

    enqueued = {k: float(base[k]) for k in keys}
    if tune_threshold:
        if regime == "cold":
            enqueued["cold_threshold_c"] = -12.0
        else:
            enqueued["hot_threshold_c"] = 22.0
    return enqueued


def _evaluate_policy(
    policy_kwargs: dict[str, Any],
    scenarios: list[str],
    steps: int,
    workers: int,
    pool: ProcessPoolExecutor,
) -> dict[str, Any]:
    """Đánh giá song song một cấu hình `HybridHBDPolicy` trên danh sách kịch bản."""
    spec = "hbdjson:" + json.dumps(policy_kwargs, separators=(",", ":"))
    t0 = time.time()
    futures = {pool.submit(_run_one, spec, sc, steps): sc for sc in scenarios}
    rows: list[dict[str, Any]] = []
    errors: list[str] = []

    for fut in as_completed(futures):
        sc = futures[fut]
        try:
            r = fut.result()
        except Exception as exc:
            errors.append(f"{sc}: {exc!r}")
            continue
        if "error" in r:
            errors.append(f"{sc}: {r['error']}")
            continue
        rows.append(r)

    if errors or len(rows) != len(scenarios):
        raise RuntimeError(f"Scenario evaluation failed: {errors}")

    rows.sort(key=lambda r: r["scenario"])
    return {
        "score": float(np.mean([abs(r["mean_reward"]) for r in rows])),
        "productivity_regret": float(np.mean([r["productivity_regret"] for r in rows])),
        "energy_cost": float(np.mean([r["energy_cost"] for r in rows])),
        "carbon": float(np.mean([r["carbon"] for r in rows])),
        "wall_seconds": time.time() - t0,
        "rows": rows,
    }


def _resolve_scenarios(regime: str, custom_patterns: list[str] | None) -> list[str]:
    if custom_patterns:
        matched = list_scenarios(custom_patterns)
        if not matched:
            raise SystemExit(f"Không tìm thấy kịch bản nào khớp với: {custom_patterns}")
        return matched
    defaults = DEFAULT_COLD_SCENARIOS if regime == "cold" else DEFAULT_HOT_SCENARIOS
    available = set(list_scenarios(None))
    valid = [s for s in defaults if s in available]
    if not valid:
        raise SystemExit(f"Không tìm thấy các kịch bản mặc định cho nhánh {regime}: {defaults}")
    return valid


def _optimize_single_regime(
    regime: str,
    scenarios: list[str],
    steps: int,
    trials: int,
    workers: int,
    tune_threshold: bool,
    storage_url: str,
    seed: int,
) -> tuple[dict[str, float], dict[str, Any], float]:
    import optuna

    study_name = f"hbd_{regime}_s{steps}"
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=min(6, max(2, trials // 3)))
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )

    if len(study.trials) == 0:
        study.enqueue_trial(_baseline_enqueue_dict(regime, tune_threshold))

    print(f"\n=== TỐI ƯU NHÁNH [{regime.upper()}] ===")
    print(f"Kịch bản ({len(scenarios)}): {', '.join(scenarios)}")
    print(f"Steps={steps}, Trials={trials}, Workers={workers}, TuneThreshold={tune_threshold}")
    print(f"Storage: {storage_url} (study={study_name})\n")

    pool_workers = max(1, min(workers, len(scenarios)))
    with ProcessPoolExecutor(max_workers=pool_workers) as pool:
        def objective(trial: optuna.Trial) -> float:
            params, extra_kwargs = _suggest_regime_params(trial, regime, tune_threshold)
            policy_kwargs: dict[str, Any] = {
                "regime_mode": "three",
                "regimes": {regime: params},
                **extra_kwargs,
            }
            metrics = _evaluate_policy(policy_kwargs, scenarios, steps, pool_workers, pool)

            share_key = f"regime_{regime}_share"
            avg_share = float(
                np.mean([float((r.get("policy_stats") or {}).get(share_key, 0.0)) for r in metrics["rows"]])
            )
            trial.set_user_attr("productivity_regret", metrics["productivity_regret"])
            trial.set_user_attr("energy_cost", metrics["energy_cost"])
            trial.set_user_attr("carbon", metrics["carbon"])
            trial.set_user_attr("avg_regime_share", avg_share)
            trial.set_user_attr("wall_seconds", metrics["wall_seconds"])

            per_sc = " | ".join(
                f"{r['scenario'].split('/')[-1]}={abs(r['mean_reward']):.5f}"
                f"({(r.get('policy_stats') or {}).get(share_key, 0.0)*100:.0f}%)"
                for r in metrics["rows"]
            )
            print(
                f"[{regime} #{trial.number:02d}] score={metrics['score']:.5f} "
                f"prod={metrics['productivity_regret']:.4f} en={metrics['energy_cost']:.4f} "
                f"co2={metrics['carbon']:.4f} share={avg_share*100:.0f}% "
                f"({metrics['wall_seconds']:.0f}s) :: {per_sc}",
                flush=True,
            )
            return metrics["score"]

        study.optimize(objective, n_trials=trials, catch=(RuntimeError,))

    best_trial = study.best_trial
    best_params = dict(DEFAULT_REGIMES[regime])
    best_extra: dict[str, Any] = {}
    for k, v in best_trial.params.items():
        if k in ("cold_threshold_c", "hot_threshold_c"):
            best_extra[k] = round(float(v), 3)
        else:
            best_params[k] = round(float(v), 4)
    best_params["LEAD_HOURS_PER_K"] = 0.0

    print(f"\n>>> KẾT QUẢ TỐT NHẤT [{regime.upper()}]: trial #{best_trial.number}, score={best_trial.value:.5f}")
    if best_extra:
        print(f"    Ngưỡng khí hậu: {best_extra}")
    return best_params, best_extra, float(best_trial.value)


def main() -> None:
    try:
        import optuna  # noqa: F401
    except ImportError:
        raise SystemExit(
            "Chưa cài đặt Optuna. Hãy chạy lệnh sau trong PowerShell:\n"
            "    .\\.venv\\Scripts\\python.exe -m pip install optuna"
        )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=["cold", "hot", "both"], default="both")
    parser.add_argument("--cold-scenarios", nargs="*", default=None,
                        help="Bộ lọc kịch bản riêng cho nhánh cold (mặc định: fairbanks_1, denver_8, fairbanks_7)")
    parser.add_argument("--hot-scenarios", nargs="*", default=None,
                        help="Bộ lọc kịch bản riêng cho nhánh hot (mặc định: phoenix_4, phoenix_5, singapore_4)")
    parser.add_argument("--steps", type=int, default=1008,
                        help="Số bước mỗi kịch bản (1008 = 3.5 ngày để chạy nhanh, 2016 = 1 tuần)")
    parser.add_argument("--trials", type=int, default=20,
                        help="Số lượt thử Optuna cho mỗi nhánh")
    parser.add_argument("--workers", type=int, default=6,
                        help="Số tiến trình chạy song song các kịch bản trong mỗi trial")
    parser.add_argument("--tune-threshold", action="store_true",
                        help="Cho phép Optuna tinh chỉnh thêm ngưỡng cold_threshold_c / hot_threshold_c")
    parser.add_argument("--storage", type=str, default=None,
                        help="URL SQLite lưu lịch sử để chạy tiếp (mặc định: sqlite:///results/optuna/hbd_study.db)")
    parser.add_argument("--out", type=Path, default=ROOT / "results/optuna/best_regimes.json",
                        help="Tệp JSON đầu ra tương thích với HybridHBDPolicy(regimes_path=...)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    storage_url = args.storage or f"sqlite:///{(args.out.parent / 'hbd_study.db').as_posix()}"

    # Nếu tệp best_regimes.json đã tồn tại từ lần chạy nhánh trước, nạp lại để gộp hai nhánh.
    merged_payload: dict[str, Any] = {
        "cold_threshold_c": -12.0,
        "hot_threshold_c": 22.0,
        "regimes": {k: dict(v) for k, v in DEFAULT_REGIMES.items()},
        "best_scores": {},
    }
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and "regimes" in existing:
                merged_payload.update(existing)
        except Exception:
            pass

    target_regimes = ["cold", "hot"] if args.regime == "both" else [args.regime]
    for rname in target_regimes:
        custom = args.cold_scenarios if rname == "cold" else args.hot_scenarios
        scenarios = _resolve_scenarios(rname, custom)
        best_params, best_extra, best_score = _optimize_single_regime(
            regime=rname,
            scenarios=scenarios,
            steps=args.steps,
            trials=args.trials,
            workers=args.workers,
            tune_threshold=args.tune_threshold,
            storage_url=storage_url,
            seed=args.seed,
        )
        merged_payload["regimes"][rname] = best_params
        merged_payload.update(best_extra)
        merged_payload["best_scores"][rname] = {
            "score": best_score,
            "steps": args.steps,
            "scenarios": scenarios,
        }
        args.out.write_text(json.dumps(merged_payload, indent=2), encoding="utf-8")

    rel_out = args.out.relative_to(ROOT).as_posix() if args.out.is_relative_to(ROOT) else str(args.out)
    print(f"\nĐã lưu bộ tham số tốt nhất tại: {args.out}")
    print("\nLệnh kiểm chứng lại trên toàn bộ tập dev10 (1 tuần = 2016 bước) trong PowerShell:")
    print('    $env:PYTHONPATH = "."')
    print(
        '    .\\.venv\\Scripts\\python.exe scripts/run_ablation.py '
        f'--policies hbd:default hbd:single_mild \'hbdjson:{{"regimes_path":"{rel_out}"}}\' '
        f'--scenarios dev10 --steps 2016 --workers {args.workers} '
        '--out results/ablation/hbd_optuna_dev10.json'
    )


if __name__ == "__main__":
    main()
