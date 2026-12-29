"""ER: the evolved controller, a leaky recurrent tanh network.

11 inputs (gs0-gs2, ps0-ps7) -> 6 recurrent hidden units -> 2 tanh outputs
(left and right wheel, scaled to +/-3 rad/s by robot_runtime.py).
The genome is one flat vector of real numbers (128 for 6 hidden units) that
RecurrentController cuts into weight matrices in a fixed order (see __init__).
There is no hand-coded marker latch or turn policy; the network's only
internal state is the hidden-unit vector `state`.
"""
import numpy as np

INPUT_SIZE = 11  # gs0..gs2, then ps0..ps7


def parameter_count(hidden_size):
    """Genome length: input weights + recurrent weights + hidden biases
    + output weights + output biases + leak rates (11h + h^2 + h + 2h + 2 + h)."""
    return INPUT_SIZE * hidden_size + hidden_size ** 2 + 4 * hidden_size + 2


def normalize_sensors(ground, proximity):
    """Scale raw readings to [0, 1]: ground sensors / 1023, proximity / 4095."""
    values = np.concatenate((np.asarray(ground) / 1023.0,
                             np.asarray(proximity) / 4095.0))
    if values.shape != (INPUT_SIZE,) or not np.isfinite(values).all():
        raise ValueError("Expected three finite ground and eight finite proximity readings")
    return np.clip(values, 0.0, 1.0)


class RecurrentController:
    """Network built from one genome; keeps its hidden state between steps."""

    def __init__(self, genes, hidden_size=6):
        genes = np.asarray(genes, dtype=float)
        if genes.shape != (parameter_count(hidden_size),) or not np.isfinite(genes).all():
            raise ValueError("Genotype has wrong shape or contains non-finite values")
        cursor = 0

        def take(shape):
            nonlocal cursor
            size = int(np.prod(shape))
            part = genes[cursor:cursor + size].reshape(shape).copy()
            cursor += size
            return part

        # Decode the genome in this fixed order (counts for h = 6):
        # w_input 66, w_recurrent 36, b_hidden 6, w_output 12, b_output 2, alpha 6.
        h = hidden_size
        self.w_input = take((h, INPUT_SIZE))
        self.w_recurrent = take((h, h))
        self.b_hidden = take((h,))
        self.w_output = take((2, h))
        self.b_output = take((2,))
        # Evolved update rates allow slow state as well as fast obstacle responses.
        # alpha = 0.02 + 0.98 * sigmoid(gene), so each unit's update rate is in (0.02, 1).
        self.alpha = 0.02 + 0.98 / (1.0 + np.exp(-np.clip(take((h,)), -60, 60)))
        self.state = np.zeros(h)

    def reset(self):
        """Zero the hidden state at the start of every trial."""
        self.state.fill(0.0)

    def step(self, sensors):
        """One 32 ms update: 11 normalised readings in, 2 wheel commands in [-1, 1] out."""
        sensors = np.asarray(sensors, dtype=float)
        if sensors.shape != (INPUT_SIZE,) or not np.isfinite(sensors).all():
            raise ValueError("Expected 11 finite normalized sensor values")
        inputs = 2.0 * np.clip(sensors, 0.0, 1.0) - 1.0  # [0, 1] -> [-1, 1]
        # Leaky integration: h <- h + alpha * (tanh(W_in x + W_rec h + b) - h).
        # A small alpha makes a unit change slowly.
        candidate = np.tanh(self.w_input @ inputs + self.w_recurrent @ self.state + self.b_hidden)
        self.state += self.alpha * (candidate - self.state)
        return np.tanh(self.w_output @ self.state + self.b_output)
