from controller import Robot, Receiver, Emitter
import sys
import math
import numpy as np

# =============================================================================
# BEHAVIOUR-BASED ROBOTICS (BBR) - SUBSUMPTION ARCHITECTURE MODULE
# =============================================================================
# Five behaviour layers in the style of Brooks (1986). epuck_bbr.py runs them
# every 32 ms through SubsumptionCoordinator.step():
#
#   Layer              Active when                              Inhibits
#   L5 GoalStop        wall ahead and walls on both sides       L4, L3, L2
#   L4 AvoidObstacle   wall ahead (ps0/ps7, or ps1/ps6)         L3, L2
#   L3 CueReflex       black floor under gs0-gs2 (< 0.50)       L2
#   L2 WallFollow      a side wall is near (> 0.065)            -
#   L0 Cruise          always                                   -
#
# Inhibition: an active higher layer sets `inhibited` on a lower layer, whose
#   compute() then reports itself inactive for this step.
# Suppression: of the layers still active, the highest one's wheel command is
#   used; lower layers' outputs are discarded (`suppressed`).
# Each compute(s) decides `active` and the wheel outputs from the current
# step's sensor dictionary `s` only. There is no memory variable and no flag
# that carries the cue from one step to the next.
#
# HOW THE CUE IS KEPT WITHOUT A MEMORY VARIABLE (embodied memory):
# - The corridor is 10.7 cm wide (left wall face at X = -0.045, right wall
#   face at X = +0.062) and the e-puck is 7.0 cm wide, so it can run along
#   either wall. The robot drives towards -Z, so its left side (ps5, ps6)
#   faces -X and its right side (ps1, ps2) faces +X.
# - T-Maze A (no marker): L0 Cruise drifts the robot to the LEFT wall and L2
#   WallFollow keeps it there (target ps5 = 0.13). When the left wall ends at
#   the junction, the same rule steers it LEFT into the left reward arm.
# - T-Maze B (black marker at Z 0.153 to 0.233): while the ground sensors
#   read black, L3 CueReflex inhibits L2 and steers the robot across to the
#   RIGHT wall. Past the marker L3 switches off, L2 finds the right wall
#   nearer, follows it (target ps2 = 0.13) and turns RIGHT where it ends.
# =============================================================================


class Behavior:
    """Base class for a purely reactive Subsumption Architecture behavior layer."""
    def __init__(self, name, priority):
        self.name = name
        self.priority = priority
        self.active = False
        self.inhibited = False
        self.suppressed = False
        self.output_left = 0.0
        self.output_right = 0.0

    def reset(self):
        self.active = False
        self.inhibited = False
        self.suppressed = False
        self.output_left = 0.0
        self.output_right = 0.0

    def compute(self, s):
        """Purely reactive evaluation of current timestep sensors `s`."""
        raise NotImplementedError


class GoalStopBehavior(Behavior):
    """
    Layer 5 (Priority 5 - Highest): Goal / Dead-End Stop Behavior
    -------------------------------------------------------------
    - Precondition: Robot reaches the closed end of either the Left or Right
      T-maze reward arm (front sensors and both side/corner sensors detect
      enclosing walls simultaneously).
    - Action: Halts both wheels (velocity = 0.0).
    - Subsumption: Inhibits and suppresses all lower layers.
    """
    def __init__(self):
        super().__init__("L5_GoalStop", priority=5)

    def compute(self, s):
        if self.inhibited:
            self.active = False
            return

        front_close = (s['ps0'] > 0.12 and s['ps7'] > 0.12)
        both_sides_walled = (max(s['ps5'], s['ps6']) > 0.08) and (max(s['ps2'], s['ps1']) > 0.08)

        if front_close and both_sides_walled:
            self.active = True
            self.output_left = 0.0
            self.output_right = 0.0
        else:
            self.active = False


class EmergencyAvoidBehavior(Behavior):
    """
    Layer 4 (Priority 4): Front Wall / Corner Collision Avoidance
    -------------------------------------------------------------
    - Precondition: Front or front-diagonal proximity sensors (ps0, ps7, ps1, ps6)
      detect a wall directly ahead (e.g., the far wall of the T-junction when
      entering an arm).
    - Action: Turns away from the side with higher proximity pressure (steering
      toward the open arm).
    - Subsumption: Inhibits L3 and L2 and suppresses lower outputs.
    """
    def __init__(self):
        super().__init__("L4_AvoidObstacle", priority=4)

    def compute(self, s):
        if self.inhibited:
            self.active = False
            return

        front_max = max(s['ps0'], s['ps7'], s['ps1'] * 0.7, s['ps6'] * 0.7)
        if front_max > 0.10:
            self.active = True
            left_pressure = s['ps7'] * 1.2 + s['ps6'] * 1.0 + s['ps5'] * 0.8
            right_pressure = s['ps0'] * 1.2 + s['ps1'] * 1.0 + s['ps2'] * 0.8

            # ps5-ps7 are on the robot's left, ps0-ps2 on its right.
            # More pressure on the left -> pivot RIGHT (left wheel forward,
            # right wheel back); otherwise pivot LEFT.
            if left_pressure > right_pressure:
                self.output_left = 0.65
                self.output_right = -0.50
            else:
                self.output_left = -0.50
                self.output_right = 0.65
        else:
            self.active = False


class CueReflexBehavior(Behavior):
    """
    Layer 3 (Priority 3): Ground Cue Lateral Shift Reflex
    -----------------------------------------------------
    - Precondition: Ground sensors (gs0, gs1, gs2) currently detect the black
      floor marker (normalized reflectance < 0.50).
    - Action: Shifts the robot laterally toward the RIGHT wall of the corridor
      (the robot's right sensor `ps2` faces the right wall at X = +0.062).
      The robot faces -Z, so its RIGHT side is +X, and turning right requires
      `output_left > output_right`. Once `ps2 >= 0.11` or `ps1 >= 0.10` (close
      to the right wall), it counter-steers slightly (`output_left <
      output_right`) so the robot runs parallel to the right wall when it
      leaves the marker.
    - Subsumption: Inhibits Layer 2 while over the black marker.
    """
    def __init__(self):
        super().__init__("L3_CueReflex", priority=3)

    def compute(self, s):
        if self.inhibited:
            self.active = False
            return

        ground_min = min(s['gs0'], s['gs1'], s['gs2'])
        if ground_min < 0.50:
            self.active = True
            # Move toward the right wall (ps2 side, +X in world coordinates)
            if s['ps2'] < 0.11 and s['ps1'] < 0.10:
                # Veer right toward right wall
                self.output_left = 0.85
                self.output_right = 0.20
            else:
                # Close to right wall -> straighten out parallel to right wall
                self.output_left = 0.45
                self.output_right = 0.85
        else:
            self.active = False


class WallFollowBehavior(Behavior):
    """
    Layer 2 (Priority 2): Symmetric Proximity Wall-Following & Corner Turning
    -------------------------------------------------------------------------
    - Precondition: Either the left side (`ps5`, `ps6`) or the right side
      (`ps2`, `ps1`) senses a nearby wall above the close-following threshold
      (`> 0.065`).
    - Action:
      * If closer to the right wall (`ps2 + 0.8*ps1 > ps5 + 0.8*ps6`), regulates distance
        to the right wall at `target = 0.13` (strongly hugging the right side of
        the corridor). As the right wall opens at the T-junction (`ps2` drops),
        the proportional error `target - ps2 > 0` automatically steers the robot
        RIGHT into the right T-maze arm!
      * If closer to the left wall (`ps5 + 0.8*ps6 >= ps2 + 0.8*ps1`), regulates distance
        to the left wall at `target = 0.13` (strongly hugging the left side of
        the corridor). As the left wall opens at the T-junction (`ps5` drops),
        the proportional error `target - ps5 > 0` automatically steers the robot
        LEFT into the left T-maze arm!
    """
    def __init__(self):
        super().__init__("L2_WallFollow", priority=2)

    def compute(self, s):
        if self.inhibited:
            self.active = False
            return

        left_prox = s['ps5'] + s['ps6'] * 0.8
        right_prox = s['ps2'] + s['ps1'] * 0.8

        # Only active when clearly hugging one of the walls (or turning its corner)
        if max(s['ps5'], s['ps2'], s['ps6'], s['ps1']) > 0.065:
            self.active = True
            target = 0.13  # Strong wall-hugging setpoint (ps ~ 0.13 vs opposite wall ~ 0.04)

            if right_prox > left_prox:
                # Hugging RIGHT wall (ps2 side, +X in world)
                # If ps2 < target (too far from right wall or corner opening), steer RIGHT (left > right)
                error = target - s['ps2']
                diag_repel = max(0.0, s['ps1'] - 0.09) * 2.5
                steer = np.clip(error * 5.0 - diag_repel, -0.55, 0.55)
                self.output_left = np.clip(0.80 + steer, -1.0, 1.0)
                self.output_right = np.clip(0.80 - steer, -1.0, 1.0)
            else:
                # Hugging LEFT wall (ps5 side, -X in world)
                # If ps5 < target (too far from left wall or corner opening), steer LEFT (right > left)
                error = target - s['ps5']
                diag_repel = max(0.0, s['ps6'] - 0.09) * 2.5
                steer = np.clip(error * 5.0 - diag_repel, -0.55, 0.55)
                self.output_left = np.clip(0.80 - steer, -1.0, 1.0)
                self.output_right = np.clip(0.80 + steer, -1.0, 1.0)
        else:
            self.active = False


class DefaultCruiseBehavior(Behavior):
    """
    Layer 0 (Priority 0 - Lowest): Base Forward Cruise with Gentle Left Bias
    ------------------------------------------------------------------------
    - Precondition: Always active when no higher layer subsumes it (e.g., at
      initial spawn in the center of the corridor where both `ps5 < 0.065` and
      `ps2 < 0.065`, or briefly in the open center of the T-junction).
    - Action: Drives forward with a gentle left bias (`left = 0.72, right = 0.80`),
      which smoothly brings the robot from the center of the corridor (`X = 0.007`)
      over to the LEFT wall (`X = -0.004`, `ps5 > 0.12`) before reaching the cue
      region, without overriding the wall-side position in the 6 cm junction gap.
    """
    def __init__(self):
        super().__init__("L0_Cruise", priority=0)

    def compute(self, s):
        self.active = True
        self.output_left = 0.72
        self.output_right = 0.80
