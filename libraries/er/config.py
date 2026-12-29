"""Single configuration shared by the controller, trainer and reporting tools.

All ER settings live in config/er.json (seed, network size, GA settings, trial
length, noise level, output folder). load_config() reads it and rejects
invalid values before any Webots trial starts.
"""
import json
import math
from pathlib import Path

# Project root (this file is in libraries/er/).
ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    """Read config/er.json (or another file, relative to the project root) and validate it."""
    path = Path(path) if path else ROOT / "config/er.json"
    if not path.is_absolute():
        path = ROOT / path
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key in ("time_step_ms", "hidden_size", "population_size", "generations",
                "tournament_size", "training_repeats", "evaluation_repeats"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(cfg["elite_count"]) is not int or not 1 <= cfg["elite_count"] < cfg["population_size"]:
        raise ValueError("Require 1 <= elite_count < population_size")
    for key in ("trial_seconds", "max_wheel_speed", "mutation_sigma", "gene_bound"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("crossover_probability", "mutation_probability"):
        if not 0 <= cfg[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    if not math.isfinite(cfg["robustness_noise_std"]) or cfg["robustness_noise_std"] < 0:
        raise ValueError("robustness_noise_std must be finite and nonnegative")
    if cfg["trial_seconds"] < cfg["time_step_ms"] / 1000:
        raise ValueError("Trial must last at least one control step")
    if cfg["max_wheel_speed"] > 3.0:
        raise ValueError("Keep the shared evaluation wheel bound at or below 3 rad/s")
    # Results must stay inside the project, so the paths remain relative.
    output = Path(cfg["output_dir"])
    if output.is_absolute() or ".." in output.parts:
        raise ValueError("output_dir must be a relative path within the project root")
    return cfg
