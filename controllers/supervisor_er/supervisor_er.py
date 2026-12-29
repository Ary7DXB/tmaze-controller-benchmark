"""ER: Webots supervisor for training and evaluating the evolved network.

World: worlds/e-puck_Robotics_TMaze_ER.wbt (robot controller: "epuck_er").
Keys in the 3D view: S = train a new run, C = resume the latest run,
R = demo the frozen best model (one trial per maze), E = full evaluation.
tools/run_er.py runs the same modes without the GUI (ER_MODE environment variable).
Runs are saved in results/er/seed<seed>_<date>_<id>/; results/er/latest_run.json
points to the run used by C, R and E.
"""
from pathlib import Path
from datetime import datetime
import json
import os
import sys
import uuid
import numpy as np

# Project root (this file is in controllers/supervisor_er/); every path below
# is relative to it, so the project runs from any folder.
ROOT = Path(__file__).resolve().parents[2]
# The ER code (network, GA, fitness, evaluator) is the package libraries/er.
sys.path.insert(0, str(ROOT / "libraries"))
from controller import Supervisor, Keyboard
from er.config import load_config
from er.evaluator import WebotsEvaluator
from er.experiment import train, evaluate
from er.network import parameter_count
from er.storage import save_json


def main():
    supervisor = Supervisor()
    # Settings (population, generations, seed, ...) from config/er.json, or from
    # the file named in ER_CONFIG.
    cfg = load_config(os.environ.get("ER_CONFIG"))
    base = ROOT / cfg["output_dir"]
    # latest_run.json names the run folder that C, R and E use by default.
    latest = base / "latest_run.json"

    def execute(mode):
        """Pick the run folder (new for train, existing otherwise) and run one mode."""
        nonlocal cfg
        # ER_RUN_DIR (set by tools/run_er.py --run-dir) overrides latest_run.json.
        selected = os.environ.get("ER_RUN_DIR")
        if mode in ("resume", "evaluate", "demo"):
            # These modes reuse an existing run: find its folder ...
            if selected:
                run = Path(selected)
                if not run.is_absolute():
                    run = ROOT / run
            elif latest.exists():
                run = ROOT / json.loads(latest.read_text())["run_dir"]
            else:
                raise FileNotFoundError("No trained run. Press S or run tools/run_er.py train first.")
            # ... and use the settings saved with that run, not the current
            # config file, so a resumed or re-evaluated run stays consistent.
            cfg = json.loads((run / "metadata.json").read_text())["config"]
        else:
            # train and smoke start a new folder: results/er/seed<seed>_<date>_<id>.
            cfg = load_config(os.environ.get("ER_CONFIG"))
            run = ROOT / cfg["output_dir"] / ("seed" + str(cfg["seed"]) + "_" +
                  datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
        # smoke: short communication/reset/motion check, not used for results.
        if mode == "smoke":
            smoke_cfg = {**cfg, "trial_seconds": 1.024}
            evaluator = WebotsEvaluator(supervisor, smoke_cfg)
            # An all-zero genome gives zero wheel speeds: checks that a trial
            # starts, resets and records telemetry in both mazes.
            genes = np.zeros(parameter_count(cfg["hidden_size"]))
            trials = [evaluator.run_trial(genes, maze, cfg["seed"], condition="smoke", trace=True) for maze in ("A", "B")]
            # Then set the two output biases (just before the 6 leak-rate genes)
            # to 2.0: both wheels turn forward, so the robot must move down the stem.
            output_bias_start = len(genes) - cfg["hidden_size"] - 2
            genes[output_bias_start:output_bias_start + 2] = 2.0
            powered = evaluator.run_trial(genes, "A", cfg["seed"], condition="smoke_forward", trace=True)
            save_json(run / "smoke.json", {"purpose": "Communication, reset and motion check", "trials": trials + [powered]})
            # The robot drives towards -Z, so z must fall by at least 2 cm.
            forward_distance = powered["trajectory"][0]["z"] - powered["final_position"][2]
            if forward_distance < 0.02:
                raise RuntimeError("Powered smoke trial did not advance down the maze stem")
            print(f"Smoke test completed: {run}", flush=True)
            return
        # One evaluator runs every Webots trial: reset pose and marker, run the
        # robot, score it (libraries/er/evaluator.py and metrics.py).
        evaluator = WebotsEvaluator(supervisor, cfg)
        if mode == "train":
            # Point latest_run.json at the new run first, so C can resume it
            # if training stops part-way.
            save_json(latest, {"run_dir": run.relative_to(ROOT).as_posix()})
            train(evaluator, cfg, run)
        elif mode == "resume":
            train(evaluator, cfg, run, resume=True)
        else:
            # demo: one trial per maze with the frozen best model; evaluate:
            # repeats in both mazes, with and without sensor noise.
            evaluate(evaluator, cfg, run, demo=mode == "demo")
        print(f"Results: {run}", flush=True)

    # Headless use (tools/run_er.py sets ER_MODE): run one mode, then quit
    # Webots with exit status 0 (success) or 1 (error) for the launcher.
    mode = os.environ.get("ER_MODE", "interactive")
    if mode != "interactive":
        try:
            if mode not in ("train", "resume", "evaluate", "demo", "smoke"):
                raise ValueError("Unknown ER_MODE: " + mode)
            execute(mode)
        except Exception:
            import traceback
            traceback.print_exc()
            supervisor.simulationQuit(1)
        else:
            supervisor.simulationQuit(0)
        return
    # Interactive use: wait for a key press in the 3D view.
    keyboard = Keyboard()
    keyboard.enable(cfg["time_step_ms"])
    print("ER: click the 3D window. S=train, C=resume, R=demo, E=evaluate.", flush=True)
    actions = {ord("S"): "train", ord("C"): "resume", ord("R"): "demo", ord("E"): "evaluate"}
    while supervisor.step(cfg["time_step_ms"]) != -1:
        key = keyboard.getKey()
        # Accept lower-case keys too (a-z -> A-Z).
        if ord("a") <= key <= ord("z"):
            key -= 32
        if key in actions:
            try:
                execute(actions[key])
            except Exception as error:
                print(f"ER error: {error}", flush=True)


if __name__ == "__main__":
    main()
