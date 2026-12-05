"""Competition entry point for the supervisory PID controller.

The evaluator imports :class:`TransferPolicy` by name. Keeping this adapter
separate from the controller makes it easy to run the same policy locally and
in Kaggle without changing the evaluator.
"""

from smart_buildings.baselines.supervisory_pid import SupervisoryPIDPolicy


class TransferPolicy(SupervisoryPIDPolicy):
    """Submission policy using PID plus occupancy-aware supervisory modes."""

    name = "transfer"
