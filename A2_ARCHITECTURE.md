# A2 architecture — verified against implementation

This document describes the current code in `smart_buildings/baselines/a2_policy.py`, its `TransferPolicy` adapter, and the focused tests in `a2_policy_test.py`. It distinguishes unit-tested behavior from simulator or Kaggle behavior that has not yet been measured.

## Runtime path

```text
Kaggle observation + building metadata
        → TransferPolicy
        → A2Policy (PIDPolicy subclass)
        → recovery decision and optional target-band override
        → PIDPolicy action
        → action shape/range validation
        → Kaggle inference gateway
```

`TransferPolicy` inherits `A2Policy`; `A2Policy` inherits the shipped `PIDPolicy`. The PID continues to produce both continuous and discrete actions. A2 does not replace the low-level actuator mapping.

## Observation mapping and occupancy

Zone temperatures are located through the AHU-to-zone mapping already built by `PIDPolicy`; observation values are denormalized with the zone-temperature mean and standard deviation from metadata. `comfort_mode_now`, `comfort_mode_soon`, and `num_occupants` are resolved by field name, not vector offsets.

Occupancy is required. Construction raises `ValueError` if `num_occupants` or `occupancy_normalization.offset/scale` is absent or invalid. The simulator computes:

```text
normalized_occupants = (physical_occupants - offset) / scale
physical_occupants = normalized_occupants * scale + offset
```

`evaluate.py` supplies the metadata using the simulator's configured occupancy normalization constant (`offset=C`, `scale=C+1`). Occupied is `physical_occupants >= 0.5`, tolerating float32 round-trip error while separating zero from one person.

**Integration check required:** confirm the Kaggle gateway provides this `occupancy_normalization` metadata. Local evaluator metadata does; a local unit test cannot establish what hidden-building metadata contains.

## Recovery triggers

For each zone, A2 defines:

```text
comfort band = metadata comfort_temp_window
guard band = comfort band expanded by 0.25 K on both sides
recovery target = comfort band contracted by 0.25 K on both sides
```

Recovery enters immediately when any of these conditions holds:

- Any zone is outside the guard band.
- A zone's short-horizon predicted temperature crosses the guard while its current temperature remains within the guard.
- Comfort mode is active, physical occupancy is at least 0.5, and any zone is outside the comfort band.
- `comfort_mode_soon` is active, at least one zone is outside the recovery target, and the worst-zone recovery estimate plus margin reaches the lookahead threshold.

The prototype uses a 6-step safety margin, 12-step fallback lookahead, and 6-step drift horizon. One step is five minutes. The margin/lookahead choice is recorded in `PROPOSED_ARCHITECTURE.md` and `VERSION_CHECKLIST.md`; it has not been calibrated using development or holdout outcomes.

## Recovery estimate and state

Each zone stores recent temperatures, signed median temperature change, directional heating/cooling EWMA estimates, and rate age. Recovery time is estimated to the inner recovery target using the direction-specific rate. Stale rate estimates older than 72 steps use the fixed fallback rate of 0.01 K/step. The overall estimate is the maximum across zones; an empty recovery set has estimate zero.

Rate direction currently uses AHU run state and AHU supply-temperature command as a proxy for zone conditioning. It does not observe zone reheat/damper action when estimating the zone's thermal response. This is an explicit prototype limitation; the rates have not been validated against measured recovery duration.

On entering recovery, the PID comfort and eco windows are temporarily replaced by the inner recovery target. Both are restored after action generation, including when recovery is disabled. With `enable_recovery=False`, no recovery transitions or recovery counters run, and action generation follows `PIDPolicy` directly.

Recovery exits after six consecutive steps with no zone outside the recovery target and no fast drift. After a deadline-caused exit, deadline-only re-entry is suppressed for 12 steps. Guard, fast-drift, and occupied comfort triggers bypass that cooldown. Current implementation counts both entry causes (`recovery_reasons`) and per-step active causes (`active_recovery_reasons`).

## Action contract

Before returning, A2 converts actions to `float32` continuous and `int32` discrete arrays, checks exact shapes from `action_spec`, verifies continuous values are finite and in `[-1, 1]`, and verifies discrete values are 0 or 1. Invalid output raises `ValueError`.

## What has been verified

The synthetic unit suite covers:

- Disabled recovery and enabled-but-inactive recovery matching `PIDPolicy` actions (`1e-6` continuous tolerance; exact discrete equality).
- Immediate guard and occupied comfort recovery entry.
- Deadline threshold behavior, deadline cooldown, guard bypass, and no cooldown after a guard-only recovery.
- Oscillation around the lower recovery target.
- Empty and multi-zone worst-case aggregation.
- Stale-rate fallback and occupancy metadata validation/round-trip for zero, one, and two occupants.

These tests exercise policy logic with synthetic metadata and observations. They do not prove that the Kaggle gateway supplies the custom occupancy metadata, nor do they measure score, comfort, energy, carbon, recovery accuracy, or behavior across real development scenarios. The local evaluator has not yet completed a development rollout in the current environment.

## Submission layout

The Kaggle notebook searches the attached Dataset under `/kaggle/input` for one source tree containing:

```text
smart_buildings/__init__.py
smart_buildings/baselines/a2_policy.py
smart_buildings/baselines/transfer_policy.py
smart_buildings/baselines/pid.py
```

It then imports `TransferPolicy`, verifies that it inherits `A2Policy`, and starts the official inference server. Attach the source Dataset and the Smart Buildings competition input before running the notebook.
