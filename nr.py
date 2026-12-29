"""
NR: Neurorobotics (NR) - spiking controller and its Webots infrastructure.

Sections of this file:
  1. SpikingController  five leaky integrate-and-fire (LIF) cells: a memory
                        cell M that holds the floor cue, and four motor cells
                        L+, L-, R+, R- whose firing rates set the wheel speeds
  2. outcome/summarize  supervisor-side scoring of a trial (success, wrong turn)
  3. WebotsEvaluator    supervisor side: resets the robot, runs one trial, records
                        trajectory, contacts and telemetry
  4. RobotRuntime       robot side: reads sensors, adds noise, steps the network,
                        drives the wheels, sends telemetry
  5. run_replay         feeds recorded inputs back into the network offline
                        (NR replay study: replay vs closed loop)

Entry points: controllers/epuck_nr (robot), controllers/supervisor_nr (supervisor),
tools/run_nr.py (launcher). Benchmark reuses RobotRuntime and WebotsEvaluator.
Parameters are hand-set in config/nr.json; nothing in this controller is trained.
"""
import numpy as np
import math
import json
import uuid
import time
import gzip
import hashlib


def normalize_sensors(ground, proximity):
    """Scale raw readings to [0, 1]: ground sensors / 1023, proximity / 4095."""
    values = np.r_[np.asarray(ground) / 1023.0, np.asarray(proximity) / 4095.0]
    if values.shape != (11,) or not np.isfinite(values).all():
        raise ValueError("Expected three ground and eight proximity readings")
    return np.clip(values, 0, 1)


class SpikingController:
    """Five LIF cells: recurrent cue memory, L+, L-, R+, R-."""

    def __init__(self, parameters):
        """parameters: threshold, tau_m, memory_gain, sensor_gain, motor_gain,
        front_gain, side_gain (see config/nr.json)."""
        self.p = dict(parameters)
        if self.p['threshold'] <= 0 or self.p['tau_m'] <= 0:
            raise ValueError('Threshold and membrane time constant must be positive')
        self.reset()

    def reset(self):
        """Clear membrane potentials, refractory timers and rates for a new trial.
        Index 0 is the memory cell M; 1-4 are the motor cells L+, L-, R+, R-."""
        self.v = np.zeros(5)
        self.refractory = np.zeros(5)
        self.rate = np.zeros(5)
        self.trace = {}

    @property
    def state(self):
        return self.v

    def step(self, sensors):
        """One 32 ms control step = 32 neural substeps of 1 ms.

        sensors: 11 normalised readings (gs0-gs2, ps0-ps7).
        Returns the two wheel commands in [-1, 1]; RobotRuntime scales them to rad/s.
        """
        sensors = np.asarray(sensors, dtype=float)
        if sensors.shape != (11,) or not np.isfinite(sensors).all():
            raise ValueError('Invalid sensor vector')
        gs, ps = sensors[:3], sensors[3:]
        # Sensor encoding (cue): 0 on white floor, rising to 1 on the black marker.
        cue = float(np.clip((0.5 - np.min(gs)) * 4, 0, 1))
        membrane, spikes, currents = [], [], []
        dt = .001
        for _ in range(32):
            # m: memory-cell firing rate scaled to [0, 1] (100 Hz or more -> 1).
            memory = np.clip(self.rate[0] / 100., 0, 1)
            # front: wall ahead (ps0, ps7); side: left minus right wall proximity.
            front = np.clip((min(ps[0], ps[7]) - .06) * self.p['front_gain'], 0, 1)
            side = self.p['side_gain'] * (ps[5] + ps[6] - ps[2] - ps[1])
            # The memory sets the sign of the turn when a wall is ahead:
            # m = 1 -> (2m - 1) = +1, m = 0 -> -1.
            turn = (2 * memory - 1) * front + side
            forward = .78 * (1 - .8 * front)
            drive = np.clip([forward + turn, forward - turn], -1, 1)
            # Sensor encoding (motors): each wheel's drive in [-1, 1] becomes a
            # target firing rate of up to 120 Hz for its + or - cell.
            target_rate = 120 * np.array([max(drive[0], 0), max(-drive[0], 0),
                                           max(drive[1], 0), max(-drive[1], 0)])
            # Fixed reference calibration; changing actual tau/threshold is not cancelled.
            # Constant input current that makes a LIF cell (tau 20 ms, threshold 1,
            # 2 ms refractory) fire at the target rate: I = 1 / (1 - exp(-(1/r - 0.002)/0.020)).
            current = np.zeros(5)
            active = target_rate > 0
            current[1:][active] = 1 / (-np.expm1(-(1 / target_rate[active] - .002) / .020))
            current[1:] *= self.p['sensor_gain']
            # Memory cell input: the cue plus self-excitation from its own rate.
            current[0] = 4 * cue * self.p['sensor_gain'] + self.p['memory_gain'] * memory
            # LIF dynamics (exact solution over dt): v <- I + (v - I) * exp(-dt / tau_m).
            # Cells in their refractory period are held at v = 0.
            self.refractory = np.maximum(0, self.refractory - dt)
            available = self.refractory < 1e-10
            pre = current + (self.v - current) * np.exp(-dt / self.p['tau_m'])
            self.v = np.where(available, pre, 0.)
            # Spike when v reaches the threshold, then reset to 0 for 2 ms.
            fired = available & (self.v >= self.p['threshold'])
            membrane.append(self.v.tolist())
            spikes.append(fired.astype(int).tolist())
            currents.append(current.tolist())
            self.v[fired] = 0.
            self.refractory[fired] = .002
            # Spike decoding: firing rate as an exponential average (time constant 100 ms).
            decay = np.exp(-dt / .100)
            self.rate = decay * self.rate + (1 - decay) * fired / dt
        # Wheel command = (rate of + cell - rate of - cell) / 120 Hz, clipped to [-1, 1].
        wheels = np.clip(self.p['motor_gain'] * np.array([
            self.rate[1] - self.rate[2], self.rate[3] - self.rate[4]]) / 120., -1, 1)
        self.trace = {'membrane': membrane, 'spikes': spikes, 'current': currents,
                      'rate_hz': self.rate.tolist(), 'cue': cue}
        return wheels


# -----------------------------------------------------------------------------
# 2. Supervisor-only scoring; positions and maze labels never reach the network.
# -----------------------------------------------------------------------------

INITIAL_TRANSLATION = [0.007, 0.0, 0.35]
INITIAL_ROTATION = [-0.5, 0.5, 0.5, 2.09]
MARKER_POSITION = {"A": [0.01, -0.1, 0.193], "B": [0.01, -0.0249, 0.193]}
ARM_Z_MIN, ARM_Z_MAX = -0.212401, -0.107401


def outcome(maze, position):
    """Classify the robot position: success, wrong_turn, out_of_bounds, or None (running)."""
    x, y, z = position
    if not all(math.isfinite(v) for v in position):
        return "invalid_pose"
    if abs(x) > 0.46 or z < -0.46 or z > 0.46 or y < -0.03 or y > 0.10:
        return "out_of_bounds"
    if ARM_Z_MIN <= z <= ARM_Z_MAX:
        correct = (-0.417842 <= x <= -0.28) if maze == "A" else (0.28 <= x <= 0.422158)
        if correct:
            return "success"
        if (maze == "A" and x > 0.18) or (maze == "B" and x < -0.18):
            return "wrong_turn"
    return None


def summarize(trials):
    """Per condition and maze: success rate, wrong turns, time, contacts, path, effort."""
    summary = {}
    for condition in sorted({t["condition"] for t in trials}):
        summary[condition] = {}
        for maze in ("A", "B"):
            rows = [t for t in trials if t["condition"] == condition and t["maze"] == maze]
            if not rows:
                continue
            successes = [t["elapsed_s"] for t in rows if t["success"]]
            values = {
                "n": len(rows),
                "success_rate": float(np.mean([t["success"] for t in rows])),
                "wrong_turn_rate": float(np.mean([t["wrong_turn"] for t in rows])),
                "completion_time_mean_s": float(np.mean(successes)) if successes else None,
                "completion_time_std_s": float(np.std(successes)) if successes else None,
            }
            for key in ("wall_contacts", "contact_time_s", "path_length_m", "wheel_effort_rad"):
                values[key + "_mean"] = float(np.mean([t[key] for t in rows]))
                values[key + "_std"] = float(np.std([t[key] for t in rows]))
            summary[condition][maze] = values
    return summary


# -----------------------------------------------------------------------------
# 3. Supervisor side: all navigation measurements happen inside Webots.
# -----------------------------------------------------------------------------


class WebotsEvaluator:
    def __init__(self, supervisor, cfg):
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
        self.trial_id = None
        self.samples = []
        self.acks = set()

    def send(self, kind, **fields):
        self.emitter.send(json.dumps({"type": kind, "trial_id": self.trial_id, **fields},
                                     allow_nan=False).encode("utf-8"))

    def step(self):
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
        for _ in range(100):
            if ack in self.acks:
                return
            self.step()
        raise RuntimeError(f"Robot did not acknowledge {ack}; check controller errors in Webots")

    def prepare(self, parameters, seed, maze, noise_std):
        """Send the controller settings, reset pose and marker, schedule the start."""
        self.trial_id = uuid.uuid4().hex
        self.samples, self.acks = [], set()
        self.send("prepare", parameters=parameters,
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
        self.translation.setSFVec3f(INITIAL_TRANSLATION)
        self.rotation.setSFRotation(INITIAL_ROTATION)
        self.robot.resetPhysics()
        start = self.supervisor.getTime() + 5 * self.dt
        duration = math.floor(self.cfg["trial_seconds"] / self.dt + 1e-9) * self.dt
        self.send("start", start_time=start, end_time=start + duration)
        self.wait_for("scheduled")
        return start, start + duration

    def run_trial(self, parameters, maze, seed, condition="baseline", noise_std=0.0, trace=False):
        """Run one trial until success, wrong turn, out of bounds or timeout; return its record."""
        if maze not in MARKER_POSITION:
            raise ValueError("maze must be A or B")
        start, end = self.prepare(parameters, seed, maze, noise_std)
        trajectory = []
        contacts, contact_steps, in_contact = 0, 0, False
        path_length = 0.0
        previous = None
        while True:
            self.step()
            now = self.supervisor.getTime()
            if now + 1e-8 < start:
                continue
            position = self.robot.getPosition()
            # Floor/marker-top contacts have y ~ 0; count wall contacts above 5 mm.
            contact = any(point.point[1] > 0.005 for point in self.robot.getContactPoints(True))
            if previous is not None:
                path_length += math.hypot(position[0] - previous[0], position[2] - previous[2])
                contact_steps += int(contact)
                contacts += int(contact and not in_contact)
            previous, in_contact = position, contact
            trajectory.append({"time_s": round(now - start, 9), "x": position[0],
                               "z": position[2], "wall_contact": contact})
            reason = outcome(maze, position)
            if reason or now + 1e-8 >= end:
                reason = reason or "timeout"
                break
        finish = now
        self.send("stop")
        self.wait_for("stopped")
        samples = [s for s in self.samples if start - 1e-8 <= s["time"] < finish - 1e-8]
        expected = int(round((finish - start) / self.dt))
        timestamps = {round(s["time"], 8) for s in samples}
        if len(samples) != expected or len(timestamps) != expected:
            raise RuntimeError(f"Missing/duplicate telemetry: expected {expected}, got {len(samples)}")
        effort = sum(sum(abs(v) for v in s["wheels"]) * min(self.dt, finish - s["time"]) for s in samples)
        result = {"maze": maze, "condition": condition, "seed": int(seed), "noise_std": noise_std,
                  "success": reason == "success", "wrong_turn": reason == "wrong_turn", "reason": reason,
                  "elapsed_s": round(finish - start, 9), "steps": expected,
                  "wall_contacts": contacts, "contact_time_s": contact_steps * self.dt,
                  "path_length_m": path_length, "wheel_effort_rad": effort,
                  "final_position": position}
        result['neural_update_mean_ms'] = float(np.mean([s['update_seconds'] for s in samples]) * 1000) if samples else None
        result['initial_position'] = [trajectory[0]['x'], trajectory[0]['z']]
        if trace:
            result["trajectory"] = trajectory
            result["telemetry"] = [{"time_s": round(s["time"] - start, 9),
                                     **{k: s[k] for k in ("sensors", "network_inputs", "wheels", "hidden", "neural")}}
                                    for s in samples]
        return result


# -----------------------------------------------------------------------------
# 4. Robot side: Webots sense -> network update -> bounded wheel command loop.
# -----------------------------------------------------------------------------


class RobotRuntime:
    def __init__(self, robot):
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
        self.trial_id = None
        self.network = None
        self.start_time = None
        self.end_time = None
        self.last_update = None

    def send(self, kind, **fields):
        self.emitter.send(json.dumps({"type": kind, "trial_id": self.trial_id, **fields},
                                     allow_nan=False).encode("utf-8"))

    def stop(self):
        self.start_time = None
        for motor in self.motors:
            motor.setVelocity(0.0)

    def handle(self, message):
        kind = message.get("type")
        if kind == "prepare":
            self.stop()
            self.trial_id = message["trial_id"]
            self.network = SpikingController(message["parameters"])
            self.control_ms = int(message["time_step_ms"])
            if self.control_ms != 32:
                raise ValueError('This SNN integrates 32 one-millisecond substeps per control update')
            if self.control_ms < self.dt_ms or self.control_ms % self.dt_ms:
                raise ValueError("Control period must be a multiple of Webots basicTimeStep")
            self.max_speed = float(message["max_wheel_speed"])
            self.noise_std = float(message["noise_std"])
            if not 0 < self.max_speed <= 3 or not math.isfinite(self.noise_std) or self.noise_std < 0:
                raise ValueError("Invalid speed/noise configuration")
            self.rng = np.random.default_rng(message["seed"])
            self.last_update = None
            self.send("ready")
        elif message.get("trial_id") == self.trial_id:
            if kind == "start":
                self.start_time = float(message["start_time"])
                self.end_time = float(message["end_time"])
                if not self.robot.getTime() < self.start_time < self.end_time:
                    raise ValueError("Start must be scheduled in the future")
                # The supervisor restores saved joint state before scheduling each trial.
                for motor in self.motors:
                    motor.setPosition(float("inf"))
                self.network.reset()
                self.send("scheduled")
            elif kind == "stop":
                self.stop()
                self.send("stopped")

    def tick(self):
        while self.receiver.getQueueLength():
            message = json.loads(self.receiver.getString())
            self.receiver.nextPacket()
            self.handle(message)
        now = self.robot.getTime()
        if self.start_time is None or now + 1e-8 < self.start_time:
            for motor in self.motors:
                motor.setPosition(float('inf'))
                motor.setVelocity(0.)
            return
        if now + 1e-8 >= self.end_time:
            self.stop()
            return
        if self.last_update is not None and now - self.last_update < self.control_ms / 1000 - 1e-8:
            return
        raw = normalize_sensors([s.getValue() for s in self.ground],
                                [s.getValue() for s in self.proximity])
        # Robustness condition: Gaussian noise on every normalised reading (seeded per trial).
        sensed = np.clip(raw + self.rng.normal(0.0, self.noise_std, raw.size), 0.0, 1.0)
        started = time.perf_counter()
        wheels = self.network.step(sensed) * self.max_speed
        update_seconds = time.perf_counter() - started
        for motor, speed in zip(self.motors, wheels):
            motor.setVelocity(float(speed))
        self.last_update = now
        self.send("sample", time=now, sensors=raw.tolist(), network_inputs=sensed.tolist(),
                  wheels=wheels.tolist(), hidden=self.network.state.tolist(), neural=self.network.trace,
                  update_seconds=update_seconds)

    def run(self):
        while self.robot.step(self.dt_ms) != -1:
            try:
                self.tick()
            except (ValueError, KeyError, TypeError) as error:
                self.stop()
                self.send("error", message=str(error))


# -----------------------------------------------------------------------------
# 5. NR replay study replay: recorded closed-loop inputs fed back to a fresh network.
# -----------------------------------------------------------------------------
def run_replay(source, output, cfg):
    """Replay the baseline recordings with the original and two changed parameter sets.

    The unchanged network must reproduce the recorded wheels and spikes exactly.
    """
    summaries = []
    for maze in ('A', 'B'):
        name = f'baseline_baseline_{maze}_00.json.gz'
        with gzip.open(source / name, 'rt', encoding='utf-8') as stream:
            closed = json.load(stream)
        sequence = [s['network_inputs'] for s in closed['telemetry']]
        fingerprint = hashlib.sha256(json.dumps(sequence).encode()).hexdigest()
        variants = [('baseline', cfg['parameters']),
                    ('threshold_1.25', {**cfg['parameters'], 'threshold': 1.25}),
                    ('tau_0.01', {**cfg['parameters'], 'tau_m': .010})]
        for variant, parameters in variants:
            network = SpikingController(parameters)
            rows = []
            for original in closed['telemetry']:
                # Only the recorded inputs enter the network. No motor device is called.
                wheels = network.step(original['network_inputs']) * cfg['max_wheel_speed']
                rows.append({'time_s': original['time_s'], 'network_inputs': original['network_inputs'],
                             'wheels': wheels.tolist(), 'neural': network.trace})
            wheel_error = np.array([r['wheels'] for r in rows]) - np.array([r['wheels'] for r in closed['telemetry']])
            spike_differences = sum(np.count_nonzero(np.array(r['neural']['spikes']) != s['neural']['spikes'])
                                    for r, s in zip(rows, closed['telemetry']))
            result = {'maze': maze, 'variant': variant, 'source': name, 'input_sha256': fingerprint,
                      'samples': len(rows), 'wheel_rmse_vs_source_rad_s': float(np.sqrt(np.mean(wheel_error ** 2))),
                      'spike_differences_vs_source': int(spike_differences),
                      'motor_output_applied': False, 'parameters': parameters}
            if variant == 'baseline' and (np.max(np.abs(wheel_error)) > 1e-12 or spike_differences):
                raise AssertionError('Same-input/same-state replay failed to reproduce the source')
            with gzip.open(output / f'replay_{variant}_{maze}.json.gz', 'wt', encoding='utf-8') as stream:
                json.dump({**result, 'telemetry': rows}, stream, separators=(',', ':'), allow_nan=False)
            summaries.append(result)
    (output / 'summary.json').write_text(json.dumps({'source_directory': str(source), 'replays': summaries}, indent=2))
