"""Competition entry point.

The evaluator imports :class:`TransferPolicy` by name. Keeping this adapter
separate from the controller makes it easy to run the same policy locally and
in Kaggle without changing the evaluator.

Pick the submission with two constants:

* ``SUBMISSION_POLICY = "a3"``: band supervisor + PID + smoothing
  (``a1_like`` reproduces A1, Kaggle ~0.039).
* ``SUBMISSION_POLICY = "a4"``: zone-level dual-max controller with AHU
  trim & respond (see a4_policy.py). Variant ``smooth`` = A4 submission,
  ``a5`` = A5 submission (smooth + 3 K setback when unscheduled and empty).
  ``a6`` = A6 submission (a5 + oat_fix: outside-air temperature read as raw
  kelvin, so the economizer engages).
  ``a6b`` = A6b submission (a6 + 8 K heating-side setback with optimal start,
  cooling edge kept at 298 K, hot water 330-350 K by demand).
  ``a8`` = A8 submission (a6b + no recovery before weekend mornings).

``SUBMISSION_VARIANT`` names an entry of that policy's ``*_VARIANTS`` table.
Rebuild the Kaggle zip afterwards with ``python scripts/build_a3_kit.py``.
"""

from smart_buildings.baselines.a3_policy import A3_VARIANTS, A3Policy
from smart_buildings.baselines.a4_policy import A4_VARIANTS, A4Policy

SUBMISSION_POLICY = "a4"
SUBMISSION_VARIANT = "a8"

_POLICIES = {"a3": (A3Policy, A3_VARIANTS), "a4": (A4Policy, A4_VARIANTS)}
_BASE, _VARIANTS = _POLICIES[SUBMISSION_POLICY]
SUBMISSION_KWARGS = dict(_VARIANTS[SUBMISSION_VARIANT])


class TransferPolicy(_BASE):
    """Submission policy: the class and variant selected above."""

    name = "transfer"

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec, **SUBMISSION_KWARGS)
