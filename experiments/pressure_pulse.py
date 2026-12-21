"""Fixed-window pressure pulses for the Smart Buildings G pilot."""

from smart_buildings.baselines.pid import PIDPolicy


class PressurePulsePID(PIDPolicy):
    """Apply one pressure perturbation to the first active AHU at steps 575–577."""

    delta = -0.2
    key = "pressure_pulse_pid"

    def name(self):
        return self.key

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.step = 0

    def get_action(self, obs):
        action = super().get_action(obs)
        if 575 <= self.step < 578:
            for ahu_index, pressure_index in enumerate(
                self.pressure_indices[: len(self.ahu_zone_assignments)]
            ):
                if action["discrete_action"][ahu_index] == 1:
                    action["continuous_action"][pressure_index] = max(
                        -1.0,
                        min(1.0, action["continuous_action"][pressure_index] + self.delta),
                    )
                    break
        self.step += 1
        return action


class PressureShamPID(PressurePulsePID):
    delta = 0.0
    key = "pressure_sham_pid"


class PressureIncreasePID(PressurePulsePID):
    delta = 0.2
    key = "pressure_increase_pid"


def make_pressure_pulse(key, delta, target_ahu=0, start_step=575):
    """Return a named pulse policy for one fixed dose and AHU."""

    class ConfiguredPressurePulse(PressurePulsePID):
        def name(self):
            return key

        def get_action(self, obs):
            action = PIDPolicy.get_action(self, obs)
            if start_step <= self.step < start_step + 3:
                pressure_indices = self.pressure_indices[: len(self.ahu_zone_assignments)]
                if target_ahu < len(pressure_indices) and action["discrete_action"][target_ahu] == 1:
                    index = pressure_indices[target_ahu]
                    action["continuous_action"][index] = max(
                        -1.0, min(1.0, action["continuous_action"][index] + delta)
                    )
            self.step += 1
            return action

    ConfiguredPressurePulse.__name__ = f"PressurePulse_{key}"
    return ConfiguredPressurePulse
