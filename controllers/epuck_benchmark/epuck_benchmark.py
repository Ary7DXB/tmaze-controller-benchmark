"""Common robot runtime for Benchmark.

Robot controller of the e-puck (DEF Controller) in worlds/tmaze_benchmark.wbt.
It is started by Webots and driven by controllers/supervisor_benchmark.

All three controllers (BBR, ER, NR) run through the same sense-act loop, the
one already used for NR (nr.RobotRuntime), so they are measured alike:
  - every 32 ms: read 3 ground + 8 proximity sensors, scale them to [0, 1],
    add the trial's Gaussian sensor noise (none in the baseline condition),
  - pass the 11 readings to the selected controller's step(),
  - multiply its two outputs in [-1, 1] by max_wheel_speed (3 rad/s) and set
    the wheel speeds,
  - send the readings, wheel commands and controller state to the supervisor.

This file only changes how a trial is prepared: on the supervisor's
"prepare" message it builds the requested BBR, ER or NR controller (through
evaluation/controller_adapter.make_controller) instead of always the NR one.
"""

from pathlib import Path
import math
import sys
import numpy as np

# Project root (this file is in controllers/epuck_benchmark/); nr.py and the
# evaluation package are imported from there.
ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from controller import Robot
from nr import RobotRuntime
from evaluation.controller_adapter import make_controller


class BenchmarkRuntime(RobotRuntime):
    """Reuse the existing robot sensing and motor control system."""

    def handle(self, message):
        """Prepare the selected controller for a new trial."""

        # "start" and "stop" messages are handled exactly as in NR.
        if message.get("type") != "prepare":
            return super().handle(message)

        # Stop the robot before preparing the next trial.
        self.stop()

        self.trial_id = message["trial_id"]

        self.control_ms = int(message["time_step_ms"])
        self.max_speed = float(message["max_wheel_speed"])
        self.noise_std = float(message["noise_std"])

        # Validate the common experimental settings.
        if self.control_ms != 32 or self.control_ms % self.dt_ms:
            raise ValueError(
                "Expected a compatible 32 ms control period"
            )

        if (
            self.max_speed != 3.0
            or not math.isfinite(self.noise_std)
            or self.noise_std < 0
        ):
            raise ValueError("Invalid evaluation speed or noise")

        # Select the original BBR, ER or NR controller. message["parameters"]
        # is the spec built in supervisor_benchmark.read_config(), e.g.
        # {"kind": "ER", "genes": [...], "hidden_size": 6}.
        self.network = make_controller(message["parameters"])

        # Create a reproducible random number generator: it draws the sensor
        # noise, so the same seed gives the same noise to every controller.
        self.rng = np.random.default_rng(message["seed"])

        self.last_update = None

        # Inform the supervisor that the robot is ready.
        self.send("ready")


# Webots starts this file as the e-puck's controller; run() loops until the
# simulation ends.
if __name__ == "__main__":
    BenchmarkRuntime(Robot()).run()
