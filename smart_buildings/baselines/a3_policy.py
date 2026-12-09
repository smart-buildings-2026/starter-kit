"""A3: band supervisor + PID/pid_water low level + action smoothing.

Built from what A1 actually did, as measured rather than as designed:

* Occupancy in the observation is the RAW occupant count (the environment's
  ``occupancy_normalization_constant`` is 0; ``evaluate.py`` sets a private
  attribute that the environment never reads, and tells policies offset=125).
  A1 decoded it with offset 125, so it always saw >=125 people and its
  EMPTY_SAFE mode never ran. A1's gain therefore came from (a) its recovery
  band, which holds every zone inside the comfort band 24/7 and aims 0.25 K
  inside the edge, and (b) smoothing every continuous action with alpha=1/6.
* The hour-of-day features agree with ``comfort_mode_now`` (verified on a
  2-day rollout), so the schedule itself was never the problem.

A3 keeps a low-level controller untouched and decides, every step, only the
temperature band it should hold. Each mechanism is a constructor flag so it
can be ablated on paired scenarios with ``scripts/run_ablation.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from smart_buildings.baselines.pid import PIDPolicy
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

_BASES = {"pid": PIDPolicy, "pid_water": PIDWaterResetPolicy}


class A3Policy:
    """Band supervisor around a PID-family controller.

    Args:
      base: low-level controller, "pid" or "pid_water".
      band_policy:
        "schedule"       let the low-level controller pick comfort/eco by clock
                         (reproduces the base controller exactly when
                         smoothing is off and margins are zero).
        "comfort_always" hold the comfort band 24/7 (A1's effective behaviour).
        "occupancy"      comfort band while the comfort schedule is on and
                         people are present or still expected, and during the
                         ``comfort_mode_soon`` pre-conditioning hour; setback
                         band otherwise.
      comfort_margin_k: aim this far inside the comfort band (A1: 0.25 K).
      setback_k: outside comfort, hold comfort band widened by this many K
        (clipped to the eco band). None means the full eco band.
      smoothing_alpha: first-order filter on continuous actions;
        1.0 = off, 1/6 = A1.
      smooth_zone_actions: also smooth damper/reheat commands (A1 did).
      departure_dwell_steps: empty steps after people were present before the
        "occupancy" policy treats the day as over.
    """

    name = "a3"

    def __init__(
        self,
        building_meta_data,
        action_spec,
        base: str = "pid",
        band_policy: str = "comfort_always",
        comfort_margin_k: float = 0.25,
        setback_k: float | None = None,
        smoothing_alpha: float = 1.0 / 6.0,
        smooth_zone_actions: bool = True,
        departure_dwell_steps: int = 6,
    ) -> None:
        if base not in _BASES:
            raise ValueError(f"unknown base {base!r}")
        if band_policy not in {"schedule", "comfort_always", "occupancy"}:
            raise ValueError(f"unknown band_policy {band_policy!r}")
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.inner = _BASES[base](building_meta_data, action_spec)
        self.band_policy = band_policy
        self.comfort_margin_k = float(comfort_margin_k)
        self.setback_k = setback_k
        self.alpha = float(np.clip(smoothing_alpha, 0.0, 1.0))
        self.smooth_zone_actions = bool(smooth_zone_actions)
        self.departure_dwell_steps = int(departure_dwell_steps)

        self.comfort_window = tuple(map(float, building_meta_data["comfort_temp_window"]))
        self.eco_window = tuple(map(float, building_meta_data["eco_temp_window"]))

        fields = list(building_meta_data["observation_field_names"])
        index = {name: i for i, name in enumerate(fields)}
        self.comfort_now_idx = index.get("comfort_mode_now")
        self.comfort_soon_idx = index.get("comfort_mode_soon")
        self.occupancy_idx = index.get("num_occupants")

        n_cont = int(building_meta_data["n_continuous_action"])
        self._smooth_mask = np.ones(n_cont, dtype=bool)
        if not self.smooth_zone_actions:
            for zone in building_meta_data.get("zone_action_indices", {}).values():
                for idx in zone.values():
                    if 0 <= idx < n_cont:
                        self._smooth_mask[idx] = False

        self._last_continuous: np.ndarray | None = None
        self._seen_people = False
        self._empty_steps = 0
        self._mode_counts: dict[str, int] = {}

    # ------------------------------------------------------------------ inputs
    def _flag(self, obs: np.ndarray, idx: int | None) -> bool | None:
        return None if idx is None else bool(float(obs[idx]) >= 0.5)

    def _occupied(self, obs: np.ndarray) -> bool | None:
        """True when anyone is in the building.

        Robust to both encodings seen so far: raw counts (constant 0, what the
        simulator emits) give obs >= 1 when occupied and 0 when empty; the
        (n - 125) / 126 encoding gives obs < 0 for fewer than 126 people.
        """
        if self.occupancy_idx is None:
            return None
        return float(obs[self.occupancy_idx]) > 0.005

    # -------------------------------------------------------------- band logic
    def _inner_comfort_band(self) -> tuple[float, float]:
        low, high = self.comfort_window
        m = self.comfort_margin_k
        if high - low > 2 * m:
            return low + m, high - m
        mid = 0.5 * (low + high)
        return mid, mid

    def _setback_band(self) -> tuple[float, float]:
        if self.setback_k is None:
            return self.eco_window
        low, high = self.comfort_window
        return (
            max(self.eco_window[0], low - self.setback_k),
            min(self.eco_window[1], high + self.setback_k),
        )

    def _select_band(self, obs: np.ndarray) -> tuple[str, tuple[float, float] | None]:
        if self.band_policy == "schedule":
            return "SCHEDULE", None
        if self.band_policy == "comfort_always":
            return "COMFORT", self._inner_comfort_band()

        comfort_now = self._flag(obs, self.comfort_now_idx)
        comfort_soon = self._flag(obs, self.comfort_soon_idx)
        occupied = self._occupied(obs)
        if comfort_now is None:
            # No schedule signal: fall back to the controller's own clock.
            return "SCHEDULE", None

        if not comfort_now:
            self._seen_people = False
            self._empty_steps = 0
            if comfort_soon:
                return "PRECONDITION", self._inner_comfort_band()
            return "SETBACK", self._setback_band()

        if occupied is None or occupied:
            self._seen_people = self._seen_people or bool(occupied)
            self._empty_steps = 0
            return "OCCUPIED", self._inner_comfort_band()

        self._empty_steps += 1
        if self._seen_people and self._empty_steps >= self.departure_dwell_steps:
            return "DEPARTED", self._setback_band()
        return "AWAITING", self._inner_comfort_band()

    # ------------------------------------------------------------------ action
    def _smooth(self, continuous: np.ndarray) -> np.ndarray:
        if self._last_continuous is None or self.alpha >= 1.0:
            out = continuous
        else:
            blended = (1.0 - self.alpha) * self._last_continuous + self.alpha * continuous
            out = np.where(self._smooth_mask, blended, continuous)
        out = np.clip(out, -1.0, 1.0).astype(np.float32)
        self._last_continuous = out.copy()
        return out

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        mode, band = self._select_band(obs)
        self._mode_counts[mode] = self._mode_counts.get(mode, 0) + 1

        inner = self.inner
        saved = (inner.comfort_temp_window, inner.eco_temp_window)
        try:
            if band is not None:
                inner.comfort_temp_window = band
                inner.eco_temp_window = band
            action = inner.get_action(obs)
        finally:
            inner.comfort_temp_window, inner.eco_temp_window = saved

        continuous = self._smooth(np.asarray(action["continuous_action"], dtype=np.float32))
        discrete = np.asarray(action["discrete_action"], dtype=np.int32)
        self._validate(continuous, discrete)
        return {"continuous_action": continuous, "discrete_action": discrete}

    def _validate(self, continuous: np.ndarray, discrete: np.ndarray) -> None:
        cont_shape = tuple(getattr(self.action_spec["continuous_action"], "shape", continuous.shape))
        disc_shape = tuple(getattr(self.action_spec["discrete_action"], "shape", discrete.shape))
        if continuous.shape != cont_shape or discrete.shape != disc_shape:
            raise ValueError(
                f"A3 action shape {continuous.shape}/{discrete.shape}, "
                f"expected {cont_shape}/{disc_shape}"
            )
        if not np.all(np.isfinite(continuous)):
            raise ValueError("A3 produced non-finite continuous action")
        if np.any((discrete != 0) & (discrete != 1)):
            raise ValueError("A3 produced invalid discrete action")

    def stats(self) -> dict[str, int]:
        return dict(self._mode_counts)


# Named ablation variants used by scripts/run_ablation.py ("a3:NAME").
A3_VARIANTS: dict[str, dict[str, Any]] = {
    # Sanity: must reproduce PIDPolicy exactly.
    "pid_equiv": dict(base="pid", band_policy="schedule", comfort_margin_k=0.0, smoothing_alpha=1.0),
    # A1 decomposed.
    "smooth_only": dict(base="pid", band_policy="schedule", smoothing_alpha=1 / 6),
    "comfort_only": dict(base="pid", band_policy="comfort_always", smoothing_alpha=1.0),
    "a1_like": dict(base="pid", band_policy="comfort_always", smoothing_alpha=1 / 6),
    # New direction.
    "occ": dict(base="pid", band_policy="occupancy", smoothing_alpha=1 / 6),
    "water_a1": dict(base="pid_water", band_policy="comfort_always", smoothing_alpha=1 / 6),
    "water_occ": dict(base="pid_water", band_policy="occupancy", smoothing_alpha=1 / 6),
    "default": dict(base="pid", band_policy="comfort_always", smoothing_alpha=1 / 6),
}
