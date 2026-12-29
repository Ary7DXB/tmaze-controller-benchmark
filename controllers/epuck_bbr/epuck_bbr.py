"""
BBR: Behaviour-Based Robotics (BBR) controller for the e-puck T-maze.

Webots robot controller (world: worlds/e-puck_Robotics_TMaze_BBR.wbt).
Every 32 ms control step it:
  1. reads the 3 ground sensors (gs0-gs2) and 8 proximity sensors (ps0-ps7)
     and scales each reading to [0, 1]                       -> read_sensors()
  2. passes them to the subsumption coordinator, which picks one behaviour
     layer's wheel command                                    -> SubsumptionCoordinator.step()
  3. scales that command to +/-3 rad/s and drives the wheels  -> BBRController.run()
  4. sends the active layer and readings to the supervisor    -> send_telemetry()

The behaviour layers themselves are in subsumption.py:
  L5 GoalStop > L4 AvoidObstacle > L3 CueReflex > L2 WallFollow > L0 Cruise.
There is no memory variable: the cue is carried by the robot's position in
the corridor (see the header of subsumption.py).

The supervisor (controllers/supervisor_bbr) resets each trial with a "RESET"
message. Benchmark reuses SubsumptionCoordinator through
evaluation/controller_adapter.py, without this file's Webots loop.
"""
from controller import Robot, Receiver, Emitter
import sys
import math
import numpy as np
# The five behaviour layers, highest priority first (defined in subsumption.py).
from subsumption import (
    GoalStopBehavior,
    EmergencyAvoidBehavior,
    CueReflexBehavior,
    WallFollowBehavior,
    DefaultCruiseBehavior,
)


class SubsumptionCoordinator:
    """
    Coordinates the layered Subsumption Architecture:
    - Evaluates all behavior layers from highest priority to lowest priority.
    - Applies explicit cross-layer Inhibition and Output Suppression.
    - Returns the selected motor command (velocity_left, velocity_right) and
      the winning behavior name for telemetry/logging.
    """
    def __init__(self):
        self.l5_stop = GoalStopBehavior()
        self.l4_avoid = EmergencyAvoidBehavior()
        self.l3_cue = CueReflexBehavior()
        self.l2_wall = WallFollowBehavior()
        self.l0_explore = DefaultCruiseBehavior()

        # Ordered from lowest to highest priority
        self.layers = [
            self.l0_explore,
            self.l2_wall,
            self.l3_cue,
            self.l4_avoid,
            self.l5_stop,
        ]

    def reset(self):
        """Clear every layer's activation and outputs before a new trial."""
        for layer in self.layers:
            layer.reset()

    def step(self, sensors):
        """One control cycle: inhibition top-down, then suppression bottom-up.

        sensors: dict of normalised readings, keys gs0-gs2 and ps0-ps7.
        Returns (left, right, layer_name) with left/right in [-1, 1].
        """
        # Clear inhibition/suppression lines at the start of the cycle
        for layer in self.layers:
            layer.inhibited = False
            layer.suppressed = False

        # 1. Top-down evaluation & Inhibition network
        # Layer 5: Goal Stop (Highest priority)
        self.l5_stop.compute(sensors)
        if self.l5_stop.active:
            self.l4_avoid.inhibited = True
            self.l3_cue.inhibited = True
            self.l2_wall.inhibited = True

        # Layer 4: Front Obstacle Avoidance
        self.l4_avoid.compute(sensors)
        if self.l4_avoid.active:
            self.l3_cue.inhibited = True
            self.l2_wall.inhibited = True

        # Layer 3: Ground Cue Lateral Shift Reflex
        self.l3_cue.compute(sensors)
        if self.l3_cue.active:
            # L3 inhibits L2 (standard wall-following) so the robot can cross
            # from the left wall to the right wall over the black marker
            self.l2_wall.inhibited = True

        # Layer 2: Symmetric Proximity Wall Hugging & Corner Turning
        self.l2_wall.compute(sensors)

        # Layer 0: Default Explore / Cruise with Left Bias
        self.l0_explore.compute(sensors)

        # 2. Priority-based Arbitration (Suppression of lower layer outputs)
        # Walk the layers from lowest to highest priority: each active,
        # non-inhibited layer replaces (suppresses) the current winner, so the
        # highest such layer drives the wheels. L0 Cruise is always active,
        # so there is always a winner.
        winning_layer = self.l0_explore
        for layer in self.layers:
            if layer.active and not layer.inhibited:
                if winning_layer != layer:
                    winning_layer.suppressed = True
                winning_layer = layer

        return winning_layer.output_left, winning_layer.output_right, winning_layer.name


class BBRController:
    """Webots side of the BBR controller: devices, sensor scaling, motor output."""

    def __init__(self, robot):
        self.robot = robot
        self.time_step = 32  # ms (shared control interval)
        self.max_speed = 3.0  # rad/s (shared wheel-speed limit)

        # Enable Wheel Motors
        self.left_motor = self.robot.getDevice('left wheel motor')
        self.right_motor = self.robot.getDevice('right wheel motor')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        # Enable 8 Proximity Sensors (ps0..ps7)
        self.proximity_sensors = []
        for i in range(8):
            ps = self.robot.getDevice(f'ps{i}')
            ps.enable(self.time_step)
            self.proximity_sensors.append(ps)

        # Enable 3 Ground Sensors (gs0, gs1, gs2)
        self.ground_sensors = []
        for i in range(3):
            gs = self.robot.getDevice(f'gs{i}')
            gs.enable(self.time_step)
            self.ground_sensors.append(gs)

        # Enable Emitter and Receiver (communication with evaluation supervisor)
        self.emitter = self.robot.getDevice("emitter")
        self.receiver = self.robot.getDevice("receiver")
        if self.receiver is not None:
            self.receiver.enable(self.time_step)

        self.coordinator = SubsumptionCoordinator()
        self.step_count = 0

    def read_sensors(self):
        """Read and normalize ground [0, 1] and proximity [0, 1] sensors."""
        sensors = {}
        # Ground sensors: [0, 1023] -> [0.0, 1.0] (black marker ~ 0.0 - 0.35, white floor ~ 0.75 - 0.90)
        for i, gs in enumerate(self.ground_sensors):
            val = np.clip(gs.getValue(), 0.0, 1023.0)
            sensors[f'gs{i}'] = val / 1023.0

        # Proximity sensors: [0, 4095] -> [0.0, 1.0] (higher = closer to wall)
        for i, ps in enumerate(self.proximity_sensors):
            val = np.clip(ps.getValue(), 0.0, 4095.0)
            sensors[f'ps{i}'] = val / 4095.0

        return sensors

    def check_supervisor_messages(self):
        """Listen for trial reset commands from the Supervisor if running evaluations."""
        if self.receiver is None:
            return
        while self.receiver.getQueueLength() > 0:
            msg = self.receiver.getString()
            self.receiver.nextPacket()
            if msg == "RESET":
                self.coordinator.reset()
                self.step_count = 0

    def send_telemetry(self, active_layer, sensors, left_vel, right_vel):
        """Send active behavior layer and motor velocities to Supervisor for logging."""
        if self.emitter is not None:
            msg = f"bbr:{active_layer},{left_vel:.3f},{right_vel:.3f},{sensors['gs1']:.3f},{sensors['ps5']:.3f},{sensors['ps2']:.3f}"
            self.emitter.send(msg.encode("utf-8"))

    def run(self):
        """Main sense -> arbitrate -> act loop, one iteration per 32 ms step."""
        while self.robot.step(self.time_step) != -1:
            self.check_supervisor_messages()
            sensors = self.read_sensors()

            # The winning layer's command is in [-1, 1] per wheel.
            out_l, out_r, active_layer = self.coordinator.step(sensors)

            # Scale to wheel speed: the shared bound is +/-3 rad/s.
            vel_l = np.clip(out_l, -1.0, 1.0) * self.max_speed
            vel_r = np.clip(out_r, -1.0, 1.0) * self.max_speed

            self.left_motor.setVelocity(vel_l)
            self.right_motor.setVelocity(vel_r)

            self.send_telemetry(active_layer, sensors, vel_l, vel_r)
            self.step_count += 1


if __name__ == "__main__":
    robot = Robot()
    controller = BBRController(robot)
    controller.run()
