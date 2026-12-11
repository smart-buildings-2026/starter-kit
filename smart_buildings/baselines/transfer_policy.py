"""Competition entry point with HBD support, ActionSanitizer, and fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Chọn cấu hình nộp bài (trỏ thẳng vào bản HBD 2 chế độ đã chốt)
SUBMISSION_POLICY = "hbd"
SUBMISSION_VARIANT = "default"


def _load_policy_class(name: str) -> tuple[type, dict[str, dict[str, Any]]]:
    if name == "hbd":
        from smart_buildings.baselines.hbd_policy import HBD_VARIANTS, HybridHBDPolicy
        return HybridHBDPolicy, HBD_VARIANTS
    if name == "a4":
        from smart_buildings.baselines.a4_policy import A4_VARIANTS, A4Policy
        return A4Policy, A4_VARIANTS
    if name == "a3":
        from smart_buildings.baselines.a3_policy import A3_VARIANTS, A3Policy
        return A3Policy, A3_VARIANTS
    raise ValueError(f"Unknown SUBMISSION_POLICY {name!r}; expected ['a3', 'a4', 'hbd']")


_BASE, _VARIANTS = _load_policy_class(SUBMISSION_POLICY)
if SUBMISSION_VARIANT not in _VARIANTS:
    raise ValueError(
        f"Unknown SUBMISSION_VARIANT {SUBMISSION_VARIANT!r} for {SUBMISSION_POLICY!r}; "
        f"expected one of {sorted(_VARIANTS)}"
    )
SUBMISSION_KWARGS = dict(_VARIANTS[SUBMISSION_VARIANT])


def _spec_bounds(box: Any, key: str) -> tuple[tuple[int, ...], Any, Any]:
    """Lấy (shape, low, high) tương thích cả gymnasium.spaces lẫn dm_env.specs."""
    shape = tuple(int(d) for d in getattr(box, "shape", ()))
    default_lo = 0.0 if key == "discrete_action" else -1.0
    default_hi = 1.0
    lo = getattr(box, "low", getattr(box, "minimum", default_lo))
    hi = getattr(box, "high", getattr(box, "maximum", default_hi))
    if hasattr(box, "nvec") and not hasattr(box, "high"):
        lo = np.zeros_like(box.nvec, dtype=np.float64)
        hi = np.asarray(box.nvec, dtype=np.float64) - 1.0
    return shape, lo, hi


@dataclass
class ActionSanitizer:
    """Đảm bảo mọi action đều hữu hạn, đúng shape, đúng dtype và nằm trong biên action_spec."""

    spec: Any
    fixes: dict[str, int] = field(default_factory=lambda: {"nonfinite": 0, "clipped": 0, "shape": 0, "errors": 0})

    def __call__(self, action: dict[str, Any]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for key, dtype in (("continuous_action", np.float32), ("discrete_action", np.int32)):
            box = self.spec[key]
            target_shape, lo, hi = _spec_bounds(box, key)
            arr = np.asarray(action[key], dtype=np.float64).reshape(-1)
            if target_shape and arr.shape != target_shape:
                self.fixes["shape"] += 1
                arr = np.resize(arr, target_shape) if arr.size else np.zeros(target_shape)
            bad = ~np.isfinite(arr)
            if bad.any():
                self.fixes["nonfinite"] += 1
                arr = np.where(bad, 0.0, arr)
            if key == "discrete_action":
                arr = np.rint(arr)
            clipped = np.clip(arr, lo, hi)
            if np.any(clipped != arr):
                self.fixes["clipped"] += 1
            out[key] = clipped.astype(dtype)
        return out


class TransferPolicy(_BASE):
    """Submission policy: inherits the selected base class, wrapped with Sanitizer + fallback."""

    name = "transfer"

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec, **SUBMISSION_KWARGS)
        self._sanitizer = ActionSanitizer(action_spec) if action_spec is not None else None
        self._last_valid_action: dict[str, np.ndarray] | None = None
        self.controller_errors = 0

    def reset(self) -> None:
        super().reset()
        self._last_valid_action = None

    def _neutral_action(self) -> dict[str, np.ndarray]:
        if self._sanitizer is not None:
            try:
                spec = self._sanitizer.spec
                c_shape, c_lo, c_hi = _spec_bounds(spec["continuous_action"], "continuous_action")
                d_shape, d_lo, _ = _spec_bounds(spec["discrete_action"], "discrete_action")
                cont = np.broadcast_to((np.asarray(c_lo, np.float64) + np.asarray(c_hi, np.float64)) / 2.0, c_shape)
                disc = np.broadcast_to(np.asarray(d_lo, np.float64), d_shape)
                return {
                    "continuous_action": cont.astype(np.float32).copy(),
                    "discrete_action": np.rint(disc).astype(np.int32).copy(),
                }
            except Exception:
                pass
        return {
            "continuous_action": np.zeros(int(self.meta["n_continuous_action"]), dtype=np.float32),
            "discrete_action": np.zeros(int(self.meta["n_discrete_action"]), dtype=np.int32),
        }

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        try:
            action = super().get_action(obs)
        except Exception:
            self.controller_errors += 1
            action = self._last_valid_action if self._last_valid_action is not None else self._neutral_action()
        if self._sanitizer is not None:
            try:
                action = self._sanitizer(action)
            except Exception:
                self._sanitizer.fixes["errors"] += 1
                action = self._last_valid_action if self._last_valid_action is not None else self._neutral_action()
        self._last_valid_action = action
        return action

    def stats(self) -> dict[str, Any]:
        base = super().stats() if hasattr(super(), "stats") else {}
        return {
            **base,
            "controller_errors": self.controller_errors,
            "sanitizer_fixes": dict(self._sanitizer.fixes) if self._sanitizer is not None else {},
        }