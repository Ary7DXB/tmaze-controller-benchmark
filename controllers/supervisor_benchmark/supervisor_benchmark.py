"""Run common pilot and final experiments for Benchmark.

Benchmark supervisor: the Webots controller of the supervisor robot (DEF GA) in
worlds/tmaze_benchmark.wbt; the e-puck there (DEF Controller) runs
controllers/epuck_benchmark. Opening that world and pressing Run starts the whole
experiment; nothing else needs to be launched.

What it does, in order:
  1. read_config()     loads config/benchmark.json and checks that its timing and
                       speed settings equal those in config/er.json and
                       config/nr.json, so all three controllers run under the
                       same conditions; loads the frozen ER genome.
  2. run_evaluation()  for every controller (BBR, ER, NR) x maze (A, B) x
                       condition (baseline, sensor_noise) x repeat, asks the
                       robot (controllers/epuck_benchmark) to load that controller,
                       runs one trial through nr.WebotsEvaluator, and saves the
                       trial's trajectory and telemetry.

Output: a new folder results/benchmark/final/<UTC date>_<id>/ (or .../pilots/ when
"run_mode" is "pilot"), holding one <controller>_<maze>_<condition>_<repeat>.json.gz
per trial and summary.json (config, SHA-256 of every source file used, and one
line per trial). Check and analyse it with tools/validate_benchmark.py,
tools/analyse_benchmark.py and tools/plot_benchmark.py.

Seeds: trial r uses seed config["seed"] + r for every controller, maze and
condition, so all three controllers meet the same sensor noise.
"""

from datetime import datetime, timezone
from pathlib import Path
from itertools import product
import gzip
import hashlib
import json
import sys
import traceback
import uuid

# Project root (this file is in controllers/supervisor_benchmark/); all paths below
# are relative to it.
ROOT = Path(__file__).resolve().parents[2]

# nr.py is at the project root; the ER package is in libraries/er.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "libraries"))

from controller import Supervisor        # Webots API
from nr import WebotsEvaluator           # trial runner shared with NR
from er.storage import load_model, save_json


def read_config():
    """Load and validate the shared evaluation configuration."""

    cfg = json.loads(
        (ROOT / "config/benchmark.json").read_text()
    )

    er = json.loads(
        (ROOT / "config/er.json").read_text()
    )

    nr = json.loads(
        (ROOT / "config/nr.json").read_text()
    )

    # Check that the original experimental settings match.
    for key in (
        "time_step_ms",
        "trial_seconds",
        "max_wheel_speed"
    ):
        if not cfg[key] == er[key] == nr[key]:
            raise ValueError(
                f"Frozen configuration mismatch: {key}"
            )

    # Load the previously evolved model (path set by "er_model" in
    # config/benchmark.json); load_model checks its stored SHA-256 checksum.
    genes = load_model(ROOT / cfg["er_model"], er)

    # One description per controller. The supervisor sends it to the robot in
    # the "prepare" message; evaluation/controller_adapter.make_controller
    # turns it back into a controller object on the robot side.
    specs = {
        "BBR": {
            "kind": "BBR"
        },
        "ER": {
            "kind": "ER",
            "genes": genes.tolist(),
            "hidden_size": er["hidden_size"]
        },
        "NR": {
            "kind": "NR",
            "parameters": nr["parameters"]
        }
    }

    return cfg, specs


def run_evaluation(supervisor):
    """Evaluate all three controllers in both T-maze worlds."""

    cfg, specs = read_config()

    # "final" = final_repeats (10) per condition; "pilot" = pilot_repeats (1).
    mode = cfg.get("run_mode", "pilot")

    if mode not in ("pilot", "final"):
        raise ValueError("Invalid run mode")

    repeat_count = (
        cfg["final_repeats"]
        if mode == "final"
        else cfg["pilot_repeats"]
    )

    total_trials = (
        len(cfg["controllers"])
        * len(cfg["mazes"])
        * len(cfg["conditions"])
        * repeat_count
    )

    # Create a unique folder to preserve previous experiments.
    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    output = (
        ROOT / "results/benchmark"
        / ("final" if mode == "final" else "pilots")
        / (stamp + "_" + uuid.uuid4().hex[:6])
    )

    output.mkdir(parents=True, exist_ok=False)

    # Record the exact source files and model used. tools/validate_benchmark.py
    # later compares these hashes with the files on disk, so the results can
    # be traced back to the code that produced them.
    paths = [
        "config/benchmark.json",
        "config/er.json",
        "config/nr.json",
        cfg["er_model"],
        "controllers/epuck_bbr/epuck_bbr.py",
        "controllers/epuck_bbr/subsumption.py",
        "libraries/er/network.py",
        "nr.py",
        "evaluation/controller_adapter.py",
        "controllers/epuck_benchmark/epuck_benchmark.py",
        "controllers/supervisor_benchmark/supervisor_benchmark.py",
        "worlds/tmaze_benchmark.wbt",
        "worlds/ground.png"
    ]

    hashes = {
        path: hashlib.sha256(
            (ROOT / path).read_bytes()
        ).hexdigest()
        for path in paths
    }

    # Reuse the existing Webots evaluation infrastructure (nr.py): it resets
    # the robot pose, moves the floor marker into view (Maze B) or below the
    # floor (Maze A), runs the trial and measures outcome, time, wall
    # contacts and path length.
    evaluator = WebotsEvaluator(supervisor, cfg)

    trials = []

    print(
        f"BENCHMARK: {mode.title()} evaluation ({total_trials} trials)",
        flush=True
    )

    # Test every controller in both maze configurations.
    for name in cfg["controllers"]:

        for maze in cfg["mazes"]:

            for repeat, condition in product(
                range(repeat_count),
                cfg["conditions"]
            ):

                # One Webots trial. The seed depends only on the repeat, so
                # BBR, ER and NR see identical noise in repeat r.
                # noise_std is the Gaussian sensor-noise level of the
                # condition (0 for baseline, see config/benchmark.json).
                result = evaluator.run_trial(
                    specs[name],
                    maze,
                    cfg["seed"] + repeat,
                    condition=condition,
                    noise_std=cfg["conditions"][condition],
                    trace=True
                )

                result["controller"] = name
                result["repeat"] = repeat

                # Use a common name for computation time.
                result["controller_update_mean_ms"] = result.pop(
                    "neural_update_mean_ms"
                )

                # Verify all recorded wheel commands.
                if not all(
                    abs(v) <= cfg["max_wheel_speed"] + 1e-9
                    for sample in result["telemetry"]
                    for v in sample["wheels"]
                ):
                    raise RuntimeError(
                        "Wheel-speed bound exceeded"
                    )

                # Save complete trajectory and telemetry.
                path = output / (
                    f"{name}_{maze}_{condition}_{repeat:02}.json.gz"
                )

                with gzip.open(
                    path, "wt", encoding="utf-8"
                ) as stream:
                    json.dump(
                        result, stream, allow_nan=False
                    )

                # Keep the summary compact and readable.
                trials.append({
                    key: value
                    for key, value in result.items()
                    if key not in ("trajectory", "telemetry")
                })

                # Rewrite summary.json after every trial, so a stopped run
                # still leaves a valid summary of the trials completed.
                save_json(
                    output / "summary.json",
                    {
                        "purpose": "final evaluation" if mode == "final" else "pilot only",
                        "config": cfg,
                        "source_hashes": hashes,
                        "trials": trials
                    }
                )

                print(
                    f"{name} Maze {maze} [{condition}]: "
                    f"{result['reason']} in "
                    f"{result['elapsed_s']:.3f}s",
                    flush=True
                )

    print(f"{mode.title()} results: {output}", flush=True)


# Webots starts this file as the supervisor controller. The simulation is
# paused at the end, or on any error (the traceback is printed to the Webots
# console), so a failed run never continues silently.
if __name__ == "__main__":

    supervisor = Supervisor()

    try:
        run_evaluation(supervisor)

    except Exception:
        traceback.print_exc()
        supervisor.simulationSetMode(
            Supervisor.SIMULATION_MODE_PAUSE
        )

    else:
        supervisor.simulationSetMode(
            Supervisor.SIMULATION_MODE_PAUSE
        )
