"""Atomic results and versioned model files; never reuse the unrelated lab Best.npy.

The trained ER model is stored as JSON, e.g.
results/er/seed2026_20261119_001534_30bfe9/best_model.json:
  schema, hidden_size, genes (128 numbers), sha256 (checksum of the genes),
  generation, training_fitness and the config used for training.
load_model() refuses a file whose checksum, size or timing settings do not
match, so a damaged or mismatched model can never be run by mistake.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from .network import parameter_count


def save_json(path, data):
    """Write JSON through a temporary file, so an interrupted run never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(genes):
    """SHA-256 of the genes as little-endian float64 bytes (the model checksum)."""
    return hashlib.sha256(np.asarray(genes, dtype="<f8").tobytes()).hexdigest()


def save_model(path, genes, cfg, generation, fitness):
    """Save a genome with its checksum, the generation it came from and the training config."""
    save_json(path, {"schema": "er-rnn-v1", "hidden_size": cfg["hidden_size"],
                     "genes": np.asarray(genes).tolist(), "sha256": digest(genes),
                     "generation": generation, "training_fitness": fitness, "config": cfg})


def load_model(path, cfg):
    """Load and check a saved genome; raise ValueError if it does not fit cfg."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "er-rnn-v1" or data["hidden_size"] != cfg["hidden_size"]:
        raise ValueError("Model architecture differs from this configuration")
    genes = np.asarray(data["genes"], dtype=float)
    if genes.shape != (parameter_count(cfg["hidden_size"]),) or not np.isfinite(genes).all():
        raise ValueError("Invalid model genes")
    if digest(genes) != data["sha256"]:
        raise ValueError("Model checksum mismatch")
    # The model must be run with the timing and speed limit it was trained with.
    for key in ("time_step_ms", "max_wheel_speed", "trial_seconds"):
        if cfg[key] != data["config"][key]:
            raise ValueError(f"Model evaluation must preserve training {key}")
    return genes
