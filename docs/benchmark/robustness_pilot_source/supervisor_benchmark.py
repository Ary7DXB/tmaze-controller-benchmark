"""Run common baseline pilot experiments for Benchmark."""

from datetime import datetime, timezone
from pathlib import Path
from itertools import product
import gzip
import hashlib
import json
import sys
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "libraries"))

from controller import Supervisor
from nr import WebotsEvaluator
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

    # Load the previously evolved model.
    genes = load_model(ROOT / cfg["er_model"], er)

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


def run_pilot(supervisor):
    """Evaluate all three controllers in both T-maze worlds."""

    cfg, specs = read_config()

    # Create a unique folder to preserve previous experiments.
    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    output = (
        ROOT / "results/benchmark/pilots"
        / (stamp + "_" + uuid.uuid4().hex[:6])
    )

    output.mkdir(parents=True, exist_ok=False)

    # Record the exact source files and model used.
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

    # Reuse the existing Webots evaluation infrastructure.
    evaluator = WebotsEvaluator(supervisor, cfg)

    trials = []

    print(
        "BENCHMARK: Common robustness pilot (12 trials)",
        flush=True
    )

    # Test every controller in both maze configurations.
    for name in cfg["controllers"]:

        for maze in cfg["mazes"]:

            for repeat, condition in product(
                range(cfg["pilot_repeats"]),
                cfg["conditions"]
            ):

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

                save_json(
                    output / "summary.json",
                    {
                        "purpose": "pilot only",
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

    print(f"Pilot results: {output}", flush=True)


if __name__ == "__main__":

    supervisor = Supervisor()

    try:
        run_pilot(supervisor)

    except Exception:
        traceback.print_exc()
        supervisor.simulationSetMode(
            Supervisor.SIMULATION_MODE_PAUSE
        )

    else:
        supervisor.simulationSetMode(
            Supervisor.SIMULATION_MODE_PAUSE
        )
