"""Competition entry point for the supervisory PID controller.

The evaluator imports :class:`TransferPolicy` by name. Keeping this adapter
separate from the controller makes it easy to run the same policy locally and
in Kaggle without changing the evaluator.
"""

from smart_buildings.baselines.a2_policy import A2Policy


class TransferPolicy(A2Policy):
    """A2 submission: PID plus demand-triggered recovery."""

    name = "transfer"
