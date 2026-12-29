"""Webots robot entry point for ER; lab device names/channels retained.

Robot controller of the e-puck in worlds/e-puck_Robotics_TMaze_ER.wbt. It only
starts the robot-side loop; all ER code is in libraries/er:
  - robot_runtime.py  receives the genome from the supervisor, reads the
                      sensors, steps the network and drives the wheels
  - network.py        the leaky recurrent network decoded from the genome
The supervisor (controllers/supervisor_er) decides what is run: training,
the demo of the trained model, or the evaluation.
"""
from pathlib import Path
import sys
# libraries/ (two folders up from this file) holds the er package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "libraries"))
from controller import Robot
from er.robot_runtime import RobotRuntime

# Webots starts this file; run() loops until the simulation ends.
if __name__ == "__main__":
    RobotRuntime(Robot()).run()
