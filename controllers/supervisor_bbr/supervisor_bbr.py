"""
BBR: Webots supervisor that tests the BBR controller in both mazes.

World: worlds/e-puck_Robotics_TMaze_BBR.wbt (robot controller: epuck_bbr).
On start it runs Maze A, then Maze B, and saves the trajectories, active
layers and outcomes to results/bbr/new_runs/bbr_results.json (overwritten
each time). Afterwards, click the 3D view and press A, B or R (both) to
re-run trials, e.g. for recording the video.
The BBR controller has no random elements, so no seed is needed.
"""
from controller import Supervisor, Keyboard
import numpy as np
import json
import os
import sys


class SupervisorBBR:
    """
    Supervisor for testing and evaluating the Behaviour-Based Robotics (BBR)
    controller on both T-Maze configurations:
      - T-Maze A (No black marker -> Robot must turn LEFT to left reward zone)
      - T-Maze B (Black marker present -> Robot must turn RIGHT to right reward zone)
    """
    def __init__(self):
        """Find the e-puck (DEF Controller), the floor marker (DEF Mark) and the radio devices."""
        self.time_step = 32  # ms
        self.time_experiment = 35  # seconds per trial (sufficient to reach end of arm)
        self.supervisor = Supervisor()

        self.robot_node = self.supervisor.getFromDef("Controller")
        if self.robot_node is None:
            sys.stderr.write("ERROR: No DEF Controller node found in world.\n")
            sys.exit(1)

        self.trans_field = self.robot_node.getField("translation")
        self.rot_field = self.robot_node.getField("rotation")

        self.mark_node = self.supervisor.getFromDef("Mark")
        if self.mark_node is None:
            sys.stderr.write("ERROR: No DEF Mark node found in world.\n")
            sys.exit(1)
        self.mark_trans_field = self.mark_node.getField("translation")

        # emitter: sends "RESET" to the robot before each trial.
        # receiver: gets one status message per step from the robot (see run_trial).
        self.emitter = self.supervisor.getDevice("emitter")
        self.receiver = self.supervisor.getDevice("receiver")
        if self.receiver is not None:
            self.receiver.enable(self.time_step)

        # Standard initial robot pose from reference T-maze
        self.initial_robot_trans = [0.007, 0.0, 0.35]
        self.initial_robot_rot = [-0.5, 0.5, 0.5, 2.09]

        # Standard marker positions from reference T-maze (Webots 2023b)
        self.mark_maze_a = [0.01, -0.1, 0.193]     # Hidden below floor (No marker -> Turn Left)
        self.mark_maze_b = [0.01, -0.0249, 0.193]  # Visible on floor (Marker -> Turn Right)

    def reset_trial(self, maze_config="A"):
        """Reset robot pose, physics, controller state, and T-Maze marker."""
        self.trans_field.setSFVec3f(self.initial_robot_trans)
        self.rot_field.setSFRotation(self.initial_robot_rot)
        self.robot_node.resetPhysics()

        if maze_config.upper() == "A":
            self.mark_trans_field.setSFVec3f(self.mark_maze_a)
        else:
            self.mark_trans_field.setSFVec3f(self.mark_maze_b)
        self.mark_node.resetPhysics()

        # Clear receiver queue and notify controller
        if self.receiver is not None:
            while self.receiver.getQueueLength() > 0:
                self.receiver.nextPacket()
        if self.emitter is not None:
            self.emitter.send("RESET".encode("utf-8"))

        # Step once to settle reset
        self.supervisor.step(self.time_step)

    def run_trial(self, maze_config="A", max_seconds=35):
        """Run a single T-maze trial and record full trajectory and behavior logs."""
        self.reset_trial(maze_config)
        max_steps = int((max_seconds * 1000) / self.time_step)

        trajectory = []
        active_layers = []
        ground_readings = []
        goal_reached_step = None
        wrong_turn = False

        for step_idx in range(max_steps):
            if self.supervisor.step(self.time_step) == -1:
                break

            pos = self.trans_field.getSFVec3f()
            x, y, z = pos[0], pos[1], pos[2]

            # Read the robot's status messages, sent by epuck_bbr.py every step as
            # "bbr:<active layer>,<left speed>,<right speed>,<gs1>,<ps5>,<ps2>".
            # Defaults are kept if no message arrived this step.
            layer_name = "Unknown"
            gs1_val = 1.0
            ps5_val = 0.0
            ps2_val = 0.0
            if self.receiver is not None:
                while self.receiver.getQueueLength() > 0:
                    msg = self.receiver.getString()
                    self.receiver.nextPacket()
                    if msg.startswith("bbr:"):
                        parts = msg[4:].split(",")
                        layer_name = parts[0]
                        gs1_val = float(parts[3])
                        if len(parts) >= 6:
                            ps5_val = float(parts[4])
                            ps2_val = float(parts[5])

            # Log the floor-plane position (x, z), the winning layer and the
            # centre ground sensor, for the trajectory and layer figures.
            trajectory.append([round(x, 4), round(z, 4)])
            active_layers.append(layer_name)
            ground_readings.append(round(gs1_val, 4))

            # Check if robot reached the reward zone at the end of Left or Right arm
            # Top-down view (reference arena):
            # - Left arm reward zone: X < -0.28, Z < -0.08
            # - Right arm reward zone: X > +0.28, Z < -0.08
            if z < -0.08:
                if maze_config.upper() == "A":
                    if x < -0.28 and goal_reached_step is None:
                        goal_reached_step = step_idx
                        print(f"[Maze A - No Marker] SUCCESS! Turned LEFT and reached LEFT reward zone at step {step_idx} ({step_idx * self.time_step / 1000:.2f}s), pos=({x:+.3f}, {z:+.3f})")
                        break
                    elif x > 0.18:
                        wrong_turn = True
                else:
                    if x > 0.28 and goal_reached_step is None:
                        goal_reached_step = step_idx
                        print(f"[Maze B - Black Marker] SUCCESS! Turned RIGHT and reached RIGHT reward zone at step {step_idx} ({step_idx * self.time_step / 1000:.2f}s), pos=({x:+.3f}, {z:+.3f})")
                        break
                    elif x < -0.18:
                        wrong_turn = True

            # Progress line in the Webots console every 25 steps (0.8 s).
            if step_idx % 25 == 0:
                print(f"  [Maze {maze_config}] step={step_idx:04d} pos=({x:+.3f}, {z:+.3f}) layer={layer_name} gs1={gs1_val:.2f} ps5(L)={ps5_val:.3f} ps2(R)={ps2_val:.3f}")

        final_pos = self.trans_field.getSFVec3f()
        success = goal_reached_step is not None
        print(f"=== Trial Maze {maze_config} Finished: success={success}, wrong_turn={wrong_turn}, final_pos=({final_pos[0]:.3f}, {final_pos[2]:.3f}) ===")
        return {
            "maze": maze_config,
            "success": success,
            "wrong_turn": wrong_turn,
            "goal_step": goal_reached_step,
            "goal_time_s": round(goal_reached_step * self.time_step / 1000.0, 2) if goal_reached_step else None,
            "final_pos": [round(final_pos[0], 4), round(final_pos[2], 4)],
            "trajectory": trajectory,
            "active_layers": active_layers,
            "ground_readings": ground_readings,
        }


if __name__ == "__main__":
    sup = SupervisorBBR()
    keyboard = Keyboard()
    keyboard.enable(50)

    print("***************************************************************************************************")
    print("Behaviour-Based Robotics (BBR) Supervisor")
    print("Automatically running evaluation on T-Maze A (No Marker -> Left) and T-Maze B (Marker -> Right)...")
    print("After completion, click the 3D window and press [A] to re-run Maze A, [B] for Maze B, or [R] for both.")
    print("***************************************************************************************************")

    # Automatic evaluation: one trial per maze, saved as JSON for the figures.
    res_a = sup.run_trial("A", max_seconds=35)
    res_b = sup.run_trial("B", max_seconds=35)

    results = {"Maze_A": res_a, "Maze_B": res_b}
    out_path = os.path.join(os.path.dirname(__file__), "..", "..", "results", "bbr", "new_runs", "bbr_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f">>> Saved BBR evaluation telemetry to {out_path}")

    # If running in batch mode, quit Webots cleanly so CLI test finishes
    if os.environ.get("WEBOTS_BATCH_TEST") == "1":
        sup.supervisor.simulationQuit(0)

    # Interactive loop for GUI users / Video recording
    while sup.supervisor.step(sup.time_step) != -1:
        key = keyboard.getKey()
        if key in (ord('A'), ord('a')):
            sup.run_trial("A", max_seconds=35)
        elif key in (ord('B'), ord('b')):
            sup.run_trial("B", max_seconds=35)
        elif key in (ord('R'), ord('r')):
            sup.run_trial("A", max_seconds=35)
            sup.run_trial("B", max_seconds=35)
