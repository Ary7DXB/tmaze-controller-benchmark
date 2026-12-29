"""NR: Webots robot entry point for the spiking controller.

World: worlds/tmaze_nr.wbt. All logic is in nr.py (RobotRuntime + SpikingController);
the supervisor (controllers/supervisor_nr) sends the parameters for each trial.
"""
from pathlib import Path
import sys
# Make the project root importable so that nr.py can be found.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from controller import Robot
from nr import RobotRuntime
RobotRuntime(Robot()).run()
