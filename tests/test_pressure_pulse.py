from unittest.mock import patch

import pytest

from experiments.pressure_pulse import PressurePulsePID, make_pressure_pulse
from smart_buildings.baselines.pid import PIDPolicy


def _policy(policy_type, step):
    policy = object.__new__(policy_type)
    policy.step = step
    policy.pressure_indices = [0, 1]
    policy.ahu_zone_assignments = {"ahu_0": [], "ahu_1": []}
    return policy


def _action(discrete=(0, 1), continuous=(0.25, 0.4)):
    return {"discrete_action": list(discrete), "continuous_action": list(continuous)}


@pytest.mark.parametrize("step,expected", [(574, 0.4), (575, 0.2), (577, 0.2), (578, 0.4)])
def test_pressure_pulse_changes_only_the_window_steps(step, expected):
    policy = _policy(PressurePulsePID, step)
    with patch.object(PIDPolicy, "get_action", return_value=_action()):
        result = policy.get_action(None)
    assert result["continuous_action"] == pytest.approx([0.25, expected])
    assert policy.step == step + 1


def test_pressure_pulse_does_not_change_pressure_when_no_ahu_is_active():
    policy = _policy(PressurePulsePID, 575)
    with patch.object(PIDPolicy, "get_action", return_value=_action(discrete=(0, 0))):
        result = policy.get_action(None)
    assert result["continuous_action"] == [0.25, 0.4]


def test_configured_pulse_targets_only_the_requested_active_ahu_and_clips():
    policy_type = make_pressure_pulse("target_ahu_1", -0.5, target_ahu=1, start_step=4)
    policy = _policy(policy_type, 4)
    action = _action(discrete=(1, 1), continuous=(0.25, -0.9))
    with patch.object(PIDPolicy, "get_action", return_value=action):
        result = policy.get_action(None)
    assert result["continuous_action"] == pytest.approx([0.25, -1.0])


def test_configured_pulse_leaves_pressure_unchanged_when_target_ahu_is_inactive():
    policy_type = make_pressure_pulse("target_ahu_1", -0.5, target_ahu=1, start_step=4)
    policy = _policy(policy_type, 4)
    with patch.object(PIDPolicy, "get_action", return_value=_action(discrete=(1, 0))):
        result = policy.get_action(None)
    assert result["continuous_action"] == [0.25, 0.4]
