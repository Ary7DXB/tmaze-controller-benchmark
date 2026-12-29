"""Validate recorded Benchmark experimental measurements.

Usage (from the project root):
    python3 tools/validate_benchmark.py results/benchmark/final/20261205_140448_9d68ee

Checks, without Webots: that the source files still match the hashes recorded
in summary.json (comment-only edits are accepted, see
tools/source_fingerprint.py); that every expected trial is present; and,
for each trial, recomputes outcome, time, path length, contacts, speed bound
and sensor-noise level from the recorded telemetry and compares them with
the stored values. Prints PASSED lines or stops at the first failure.
"""

from pathlib import Path
import gzip
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from nr import outcome
from source_fingerprint import code_fingerprint


def check_trial(trial, summary, config):
    """Recalculate measurements from recorded trial data."""

    dt = config["time_step_ms"] / 1000
    steps = trial["steps"]

    telemetry = trial["telemetry"]
    trajectory = trial["trajectory"]

    # Check that the detailed data matches the summary.
    for key, value in summary.items():
        assert trial[key] == value, f"Mismatch: {key}"

    # Verify the number and timing of recorded samples.
    assert len(telemetry) == steps
    assert len(trajectory) == steps + 1

    np.testing.assert_allclose(
        trial["elapsed_s"], steps * dt
    )

    np.testing.assert_allclose(
        [s["time_s"] for s in telemetry],
        np.arange(steps) * dt,
        atol=1e-8,
        rtol=0
    )

    np.testing.assert_allclose(
        [s["time_s"] for s in trajectory],
        np.arange(steps + 1) * dt,
        atol=1e-8,
        rtol=0
    )

    # Verify normalised sensor readings.
    raw = np.array([
        s["sensors"] for s in telemetry
    ])

    sensed = np.array([
        s["network_inputs"] for s in telemetry
    ])

    assert raw.shape == (steps, 11)
    assert sensed.shape == (steps, 11)

    assert np.isfinite(raw).all()
    assert np.isfinite(sensed).all()

    assert np.all((raw >= 0) & (raw <= 1))
    assert np.all((sensed >= 0) & (sensed <= 1))

    # Reproduce the original seeded noise sequence.
    noise_std = config["conditions"][trial["condition"]]

    assert trial["noise_std"] == noise_std

    rng = np.random.default_rng(trial["seed"])

    noise = np.array([
        rng.normal(0.0, noise_std, 11)
        for _ in telemetry
    ])

    expected_inputs = np.clip(raw + noise, 0, 1)

    np.testing.assert_allclose(
        sensed, expected_inputs,
        atol=1e-12,
        rtol=0
    )

    # Verify the wheel-speed limits.
    wheels = np.array([
        s["wheels"] for s in telemetry
    ])

    assert wheels.shape == (steps, 2)
    assert np.isfinite(wheels).all()

    max_speed = np.max(np.abs(wheels))

    assert max_speed <= config["max_wheel_speed"] + 1e-9

    # Recalculate total wheel-motion effort.
    effort = np.sum(np.abs(wheels)) * dt

    np.testing.assert_allclose(
        effort, trial["wheel_effort_rad"]
    )

    # Recalculate the travelled path length.
    positions = np.array([
        [p["x"], p["z"]]
        for p in trajectory
    ])

    distances = np.linalg.norm(
        np.diff(positions, axis=0),
        axis=1
    )

    path_length = np.sum(distances)

    np.testing.assert_allclose(
        path_length, trial["path_length_m"]
    )

    # Verify starting and final positions.
    np.testing.assert_allclose(
        positions[0], trial["initial_position"]
    )

    np.testing.assert_allclose(
        positions[-1],
        [trial["final_position"][0],
         trial["final_position"][2]]
    )

    # Recalculate wall-contact episodes and duration.
    contacts = np.array([
        p["wall_contact"] for p in trajectory
    ], dtype=bool)

    episodes = np.sum(
        contacts[1:] & ~contacts[:-1]
    )

    duration = np.sum(contacts[1:]) * dt

    assert episodes == trial["wall_contacts"]

    np.testing.assert_allclose(
        duration, trial["contact_time_s"]
    )

    # Verify the final reward-region classification.
    reason = outcome(
        trial["maze"],
        trial["final_position"]
    )

    if reason is None:
        reason = "timeout"

    assert reason == trial["reason"]
    assert trial["success"] == (reason == "success")
    assert trial["wrong_turn"] == (reason == "wrong_turn")

    assert trial["elapsed_s"] <= config["trial_seconds"]

    assert np.isfinite(trial["controller_update_mean_ms"])
    assert trial["controller_update_mean_ms"] >= 0

    # Measure the actual difference in sensor inputs.
    sensor_rmse = np.sqrt(
        np.mean((sensed - raw) ** 2)
    )

    if noise_std > 0:
        assert sensor_rmse > 0

    return max_speed, sensor_rmse


def validate_run(folder):
    """Validate every trial in a saved experimental run."""

    summary = json.loads(
        (folder / "summary.json").read_text()
    )

    config = summary["config"]
    trials = summary["trials"]

    repeat_count = (
        config["final_repeats"]
        if config.get("run_mode") == "final"
        else config["pilot_repeats"]
    )

    # Confirm that the recorded source files are unchanged. A Python file whose
    # bytes differ is still accepted if only comments or docstrings were added
    # after the run: its code fingerprint must match the one recorded from the
    # original file (see tools/source_fingerprint.py).
    fingerprints = json.loads(
        (ROOT / "docs/benchmark/source_code_fingerprints.json").read_text()
    )["files"]
    comment_only = []
    migrated = []
    # Historical digests are not rewritten after the portfolio paths are renamed.
    # Only the explicitly recorded final run can use the migration mapping.
    migration = json.loads(
        (ROOT / "docs/benchmark/source_migration.json").read_text()
    )
    mapping = migration["files"] if folder.name == migration["run_id"] else {}

    for name, expected_hash in summary["source_hashes"].items():

        actual_hash = hashlib.sha256(
            (ROOT / name).read_bytes()
        ).hexdigest()

        if actual_hash == expected_hash:
            continue

        migrated_file = mapping.get(name)
        if (migrated_file is not None
                and migrated_file["recorded_sha256"] == expected_hash
                and migrated_file["portfolio_sha256"] == actual_hash):
            migrated.append(name)
            continue

        recorded = fingerprints.get(name)
        assert (
            recorded is not None
            and recorded["sha256"] == expected_hash
            and code_fingerprint(ROOT / name) == recorded["code_fingerprint"]
        ), f"Source changed: {name}"
        comment_only.append(name)

    if migrated:
        print("Historical source provenance: PASSED (portfolio migration mapping)")
        print("  Renamed/documented source matches the verified portfolio manifest; "
              "original run hashes are retained, not claimed to be byte-identical.")
    else:
        print("Source integrity: PASSED")
    if comment_only:
        print("  Comments/docstrings only changed since the run (code identical): "
              + ", ".join(comment_only))

    # Check that all expected trials exist exactly once.
    expected = {
        (controller, maze, condition, repeat)
        for controller in config["controllers"]
        for maze in config["mazes"]
        for condition in config["conditions"]
        for repeat in range(repeat_count)
    }

    actual = {
        (t["controller"], t["maze"],
         t["condition"], t["repeat"])
        for t in trials
    }

    assert actual == expected
    assert len(trials) == len(expected)

    print("Trial coverage: PASSED")

    starting_position = trials[0]["initial_position"]

    for entry in trials:

        controller = entry["controller"]
        maze = entry["maze"]
        condition = entry["condition"]
        repeat = entry["repeat"]

        filename = (
            f"{controller}_{maze}_{condition}"
            f"_{repeat:02}.json.gz"
        )

        # Load the original compressed experimental data.
        with gzip.open(
            folder / filename, "rt", encoding="utf-8"
        ) as stream:
            trial = json.load(stream)

        assert entry["seed"] == config["seed"] + repeat

        np.testing.assert_allclose(
            entry["initial_position"],
            starting_position,
            atol=1e-8,
            rtol=0
        )

        max_speed, sensor_rmse = check_trial(
            trial, entry, config
        )

        print(
            f"{controller} Maze {maze} "
            f"[{condition}]: PASSED | "
            f"Max speed: {max_speed:.4f} | "
            f"Sensor RMSE: {sensor_rmse:.6f}"
        )

    print()
    print("Starting positions: PASSED")
    print(f"All {len(trials)} trials validated successfully.")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python3 tools/validate_benchmark.py RUN_FOLDER"
        )

    validate_run(Path(sys.argv[1]))
