"""Connect the three frozen controllers to a common evaluation interface."""

# Benchmark runs BBR, ER and NR through the same robot runtime (nr.RobotRuntime via
# controllers/epuck_benchmark). That runtime expects every controller to offer:
#   reset()       clear all internal state before a trial
#   step(sensors) 11 normalised readings (gs0-gs2, ps0-ps7, each 0..1) in,
#                 two wheel commands in [-1, 1] out (scaled to +/-3 rad/s later)
#   state         array logged as "hidden" in the telemetry
#   trace         dict logged as "neural" in the telemetry
# The adapters below only translate this interface; they do not change or
# retrain the original controllers.

from pathlib import Path
import sys
import numpy as np

# Project root (this file is in evaluation/), so imports work from any folder.
ROOT = Path(__file__).resolve().parents[1]

# libraries/ holds the ER package (er.network).
sys.path.insert(0, str(ROOT / "libraries"))

from er.network import RecurrentController
# The NR controller lives in nr.py at the project root.
from nr import SpikingController

class BBRAdapter:

    """Adapt the original BBR controller to the common interface."""

    def __init__(self):

        """Initialise the original subsumption coordinator."""

        # The BBR code is a Webots controller folder, not a package: add it to
        # the import path and import it here, only when BBR is selected.
        sys.path.insert(
            0, str(ROOT / "controllers" / "epuck_bbr")
        )

        from epuck_bbr import SubsumptionCoordinator

        self.controller = SubsumptionCoordinator()
        self.reset()

    def reset(self):

        """Reset the behaviour layers before each trial."""

        self.controller.reset()
        # BBR keeps no internal memory between steps, so there is no hidden
        # state to log (empty array); trace records the winning layer per step.
        self.state = np.empty(0)
        self.trace = {}

    def step(self, sensors):

        """Convert sensor inputs and return bounded wheel commands."""

        # The behaviour layers read named sensors; the common runtime sends a
        # vector in this fixed order (3 ground, then 8 proximity).
        names = (
            [f"gs{i}" for i in range(3)]
            + [f"ps{i}" for i in range(8)]
        )

        readings = dict(zip(names, sensors))

        # One subsumption cycle: inhibition top-down, then the highest active
        # layer's wheel command wins (see subsumption.py).
        left, right, layer = self.controller.step(readings)

        # Logged as telemetry, e.g. to see when L3 CueReflex was active.
        self.trace = {"active_layer": layer}

        # Same output range as ER and NR, so the runtime scales all three alike.
        return np.clip([left, right], -1.0, 1.0)


class ERAdapter(RecurrentController):

    """Use the original evolved recurrent neural network."""

    def __init__(self, genes, hidden_size):
        """Load the evolved parameters without further training."""

        # RecurrentController already has reset(), step() and state (the hidden
        # vector); it only lacks the trace dict that the runtime logs.
        super().__init__(genes, hidden_size)
        self.trace = {}


def make_controller(spec):

    """Create the selected frozen controller for a new trial."""

    # spec comes from the Benchmark supervisor: {"kind": "BBR"}, or "ER" with the
    # genes of best_model.json, or "NR" with the parameters of config/nr.json.
    kind = spec["kind"]

    if kind == "BBR":
        return BBRAdapter()

    if kind == "ER":
        return ERAdapter(
            spec["genes"],
            spec["hidden_size"]
        )

    # SpikingController already matches the interface (state = membrane
    # potentials, trace = spikes and rates), so it is used unchanged.
    if kind == "NR":
        return SpikingController(spec["parameters"])

    raise ValueError(f"Unknown controller: {kind}")
