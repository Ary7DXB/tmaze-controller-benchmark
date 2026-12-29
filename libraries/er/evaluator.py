"""All robot navigation and fitness measurements happen inside Webots.

Supervisor side of one ER trial, used by training, the demo and the
evaluation (experiment.py). A trial:
  1. prepare(): send the genome to the robot, reset the e-puck to the start
     pose, move the floor marker for Maze A (hidden) or Maze B (visible), and
     schedule the start a few steps ahead;
  2. run_trial(): every 32 ms record position and wall contact until
     metrics.outcome() ends the trial (success = correct arm, wrong_turn,
     out_of_bounds) or the 35 s limit passes (timeout);
  3. stop the robot, check that no telemetry sample is missing, and compute
     time, wall contacts, path length, wheel effort and fitness.
"""
import json
import math
import uuid
import numpy as np
from .metrics import (INITIAL_TRANSLATION, INITIAL_ROTATION, MARKER_POSITION,
                      outcome, progress, trial_fitness)


class WebotsEvaluator:
    """Supervisor side of an ER trial: reset, run, measure, score.

    The robot controller (robot_runtime.py) receives the genome and settings by
    emitter/receiver messages; positions and maze labels never reach it.
    """

    def __init__(self, supervisor, cfg):
        """Find the e-puck (DEF Controller) and the floor marker (DEF Mark) in the world."""
        self.supervisor, self.cfg = supervisor, cfg
        self.dt_ms = cfg["time_step_ms"]
        self.dt = self.dt_ms / 1000.0
        basic = int(supervisor.getBasicTimeStep())
        if self.dt_ms % basic:
            raise ValueError("time_step_ms must be a multiple of basicTimeStep")
        self.robot = supervisor.getFromDef("Controller")
        self.marker = supervisor.getFromDef("Mark")
        if self.robot is None or self.marker is None:
            raise RuntimeError("Open the supplied reference T-maze world with DEF Controller and DEF Mark")
        self.translation = self.robot.getField("translation")
        self.rotation = self.robot.getField("rotation")
        self.emitter = supervisor.getDevice("emitter")
        self.receiver = supervisor.getDevice("receiver")
        self.receiver.enable(self.dt_ms)
        # Current trial: its id, the robot's telemetry samples and acknowledgements.
        self.trial_id = None
        self.samples = []
        self.acks = set()

    def send(self, kind, **fields):
        """Send one JSON message to the robot, tagged with the current trial id."""
        self.emitter.send(json.dumps({"type": kind, "trial_id": self.trial_id, **fields},
                                     allow_nan=False).encode("utf-8"))

    def step(self):
        """Advance Webots one control step and collect the robot's messages for this trial."""
        if self.supervisor.step(self.dt_ms) == -1:
            raise RuntimeError("Webots stopped during evaluation")
        while self.receiver.getQueueLength():
            packet = json.loads(self.receiver.getString())
            self.receiver.nextPacket()
            if packet.get("trial_id") != self.trial_id:
                continue
            kind = packet["type"]
            if kind == "error":
                raise RuntimeError("Robot controller: " + packet["message"])
            if kind == "sample":
                self.samples.append(packet)
            else:
                self.acks.add(kind)

    def wait_for(self, ack):
        """Step until the robot sends `ack`; fail after 100 steps rather than hang."""
        for _ in range(100):
            if ack in self.acks:
                return
            self.step()
        raise RuntimeError(f"Robot did not acknowledge {ack}; check controller errors in Webots")

    def prepare(self, genes, seed, maze, noise_std):
        """Send the genome, reset pose and marker for `maze`, and schedule the trial start."""
        self.trial_id = uuid.uuid4().hex
        self.samples, self.acks = [], set()
        self.send("prepare", genes=np.asarray(genes).tolist(), hidden_size=self.cfg["hidden_size"],
                  time_step_ms=self.dt_ms, max_wheel_speed=self.cfg["max_wheel_speed"],
                  seed=int(seed), noise_std=float(noise_std))
        self.wait_for("ready")
        # Restore wheel joint state as well as body pose; the robot has stopped.
        self.robot.loadState("__init__")
        self.translation.setSFVec3f(INITIAL_TRANSLATION)
        self.rotation.setSFRotation(INITIAL_ROTATION)
        self.robot.resetPhysics()
        self.marker.getField("translation").setSFVec3f(MARKER_POSITION[maze])
        self.marker.resetPhysics()
        for _ in range(4):
            self.step()
        # Start 5 control steps ahead so both sides begin on the same step;
        # the duration is a whole number of control steps (35 s).
        start = self.supervisor.getTime() + 5 * self.dt
        duration = math.floor(self.cfg["trial_seconds"] / self.dt + 1e-9) * self.dt
        self.send("start", start_time=start, end_time=start + duration)
        self.wait_for("scheduled")
        return start, start + duration

    def run_trial(self, genes, maze, seed, condition="baseline", noise_std=0.0, trace=False):
        """Run one trial until an outcome or the time limit; return measurements and fitness."""
        if maze not in MARKER_POSITION:
            raise ValueError("maze must be A or B")
        start, end = self.prepare(genes, seed, maze, noise_std)
        trajectory = []
        contacts, contact_steps, in_contact = 0, 0, False
        path_length, max_progress = 0.0, 0.0
        previous = None
        while True:
            self.step()
            now = self.supervisor.getTime()
            if now + 1e-8 < start:
                continue
            position = self.robot.getPosition()
            # Floor/marker-top contacts have y ~ 0; count wall contacts above 5 mm.
            contact = any(point.point[1] > 0.005 for point in self.robot.getContactPoints(True))
            # Path length in the floor plane (x, z); a wall contact is counted
            # once when it begins, contact_time counts every step in contact.
            if previous is not None:
                path_length += math.hypot(position[0] - previous[0], position[2] - previous[2])
                contact_steps += int(contact)
                contacts += int(contact and not in_contact)
            previous, in_contact = position, contact
            # Furthest progress along the correct route (used by the fitness).
            max_progress = max(max_progress, progress(maze, position[0], position[2]))
            trajectory.append({"time_s": round(now - start, 9), "x": position[0],
                               "z": position[2], "wall_contact": contact})
            # Stop at the first outcome (correct arm, wrong arm, out of bounds)
            # or at the time limit.
            reason = outcome(maze, position)
            if reason or now + 1e-8 >= end:
                reason = reason or "timeout"
                break
        finish = now
        self.send("stop")
        self.wait_for("stopped")
        # Exactly one robot sample per control step is required; otherwise the
        # trial is rejected instead of being scored on incomplete data.
        samples = [s for s in self.samples if start - 1e-8 <= s["time"] < finish - 1e-8]
        expected = int(round((finish - start) / self.dt))
        timestamps = {round(s["time"], 8) for s in samples}
        if len(samples) != expected or len(timestamps) != expected:
            raise RuntimeError(f"Missing/duplicate telemetry: expected {expected}, got {len(samples)}")
        # Wheel effort: total commanded wheel rotation (rad), both wheels.
        effort = sum(sum(abs(v) for v in s["wheels"]) * min(self.dt, finish - s["time"]) for s in samples)
        result = {"maze": maze, "condition": condition, "seed": int(seed), "noise_std": noise_std,
                  "success": reason == "success", "wrong_turn": reason == "wrong_turn", "reason": reason,
                  "elapsed_s": round(finish - start, 9), "steps": expected,
                  "wall_contacts": contacts, "contact_time_s": contact_steps * self.dt,
                  "path_length_m": path_length, "wheel_effort_rad": effort,
                  "max_progress": max_progress, "final_position": position}
        result["fitness"] = trial_fitness(result, self.cfg["trial_seconds"])
        if trace:
            result["trajectory"] = trajectory
            result["telemetry"] = [{"time_s": round(s["time"] - start, 9),
                                     **{k: s[k] for k in ("sensors", "network_inputs", "wheels", "hidden")}}
                                    for s in samples]
        return result
