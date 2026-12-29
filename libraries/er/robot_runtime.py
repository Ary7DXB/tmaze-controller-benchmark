"""Webots sense -> recurrent update -> bounded wheel command feedback loop.

Robot side of every ER trial (training, demo and evaluation). The supervisor
(libraries/er/evaluator.py) and the robot talk over the reference T-maze emitter/receiver
pair with small JSON messages:

  supervisor -> robot   "prepare"  genome, network size, seed, noise level
  robot -> supervisor   "ready"
  supervisor -> robot   "start"    start and end time of the trial
  robot -> supervisor   "scheduled", then one "sample" per 32 ms control step
  supervisor -> robot   "stop"     -> "stopped"

nr.py (NR) has a RobotRuntime with the same structure for the spiking
network. The two are kept separate so the ER code stays self-contained
and identical to the code that produced the recorded ER results.
"""
import json
import math
import numpy as np
from .network import RecurrentController, normalize_sensors


class RobotRuntime:
    """Robot side of an ER trial: builds the network from the received genome and drives the e-puck."""

    def __init__(self, robot):
        """Find and enable the e-puck devices used by the controller (reference T-maze names)."""
        self.robot = robot
        self.dt_ms = int(robot.getBasicTimeStep())
        self.motors = [robot.getDevice(name) for name in ("left wheel motor", "right wheel motor")]
        for motor in self.motors:
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)
        self.ground = [robot.getDevice(f"gs{i}") for i in range(3)]
        self.proximity = [robot.getDevice(f"ps{i}") for i in range(8)]
        self.receiver = robot.getDevice("receiver")
        self.emitter = robot.getDevice("emitter")
        for sensor in self.ground + self.proximity + [self.receiver]:
            sensor.enable(self.dt_ms)
        # Trial state: set by the supervisor's messages (see handle()).
        self.trial_id = None
        self.network = None
        self.start_time = None
        self.end_time = None
        self.last_update = None

    def send(self, kind, **fields):
        """Send one JSON message to the supervisor, tagged with the current trial id."""
        self.emitter.send(json.dumps({"type": kind, "trial_id": self.trial_id, **fields},
                                     allow_nan=False).encode("utf-8"))

    def stop(self):
        """Stop both wheels and end the current trial on the robot side."""
        self.start_time = None
        for motor in self.motors:
            motor.setVelocity(0.0)

    def handle(self, message):
        """React to one supervisor message: prepare, start or stop a trial."""
        kind = message.get("type")
        if kind == "prepare":
            self.stop()
            self.trial_id = message["trial_id"]
            # Decode the genome into weights, biases and leak rates (network.py).
            self.network = RecurrentController(message["genes"], message["hidden_size"])
            self.control_ms = int(message["time_step_ms"])
            if self.control_ms < self.dt_ms or self.control_ms % self.dt_ms:
                raise ValueError("Control period must be a multiple of Webots basicTimeStep")
            self.max_speed = float(message["max_wheel_speed"])
            self.noise_std = float(message["noise_std"])
            if not 0 < self.max_speed <= 3 or not math.isfinite(self.noise_std) or self.noise_std < 0:
                raise ValueError("Invalid speed/noise configuration")
            # Per-trial random generator for the sensor noise: same seed, same noise.
            self.rng = np.random.default_rng(message["seed"])
            self.last_update = None
            self.send("ready")
        # Messages for an older trial are ignored.
        elif message.get("trial_id") == self.trial_id:
            if kind == "start":
                self.start_time = float(message["start_time"])
                self.end_time = float(message["end_time"])
                if not self.robot.getTime() < self.start_time < self.end_time:
                    raise ValueError("Start must be scheduled in the future")
                # The supervisor restores saved joint state before scheduling each trial.
                for motor in self.motors:
                    motor.setPosition(float("inf"))
                # Clear the recurrent (memory) state so no trial sees the last one.
                self.network.reset()
                self.send("scheduled")
            elif kind == "stop":
                self.stop()
                self.send("stopped")

    def tick(self):
        """One Webots time step: read messages, then run one control update if one is due."""
        while self.receiver.getQueueLength():
            message = json.loads(self.receiver.getString())
            self.receiver.nextPacket()
            self.handle(message)
        now = self.robot.getTime()
        # Idle until the scheduled start, stop at the end time.
        if self.start_time is None or now + 1e-8 < self.start_time:
            return
        if now + 1e-8 >= self.end_time:
            self.stop()
            return
        # Update the network once per control period (32 ms), not every Webots step.
        if self.last_update is not None and now - self.last_update < self.control_ms / 1000 - 1e-8:
            return
        # 3 ground + 8 proximity readings, scaled to [0, 1].
        raw = normalize_sensors([s.getValue() for s in self.ground],
                                [s.getValue() for s in self.proximity])
        # Robustness condition: Gaussian noise on every normalised reading (seeded per trial).
        sensed = np.clip(raw + self.rng.normal(0.0, self.noise_std, raw.size), 0.0, 1.0)
        # Network outputs are in [-1, 1]; scale to wheel speed (max 3 rad/s).
        wheels = self.network.step(sensed) * self.max_speed
        for motor, speed in zip(self.motors, wheels):
            motor.setVelocity(float(speed))
        self.last_update = now
        # Telemetry for the supervisor: raw and noisy inputs, wheels, hidden state.
        self.send("sample", time=now, sensors=raw.tolist(), network_inputs=sensed.tolist(),
                  wheels=wheels.tolist(), hidden=self.network.state.tolist())

    def run(self):
        """Main loop; an invalid message stops the robot and is reported, not ignored."""
        while self.robot.step(self.dt_ms) != -1:
            try:
                self.tick()
            except (ValueError, KeyError, TypeError) as error:
                self.stop()
                self.send("error", message=str(error))
