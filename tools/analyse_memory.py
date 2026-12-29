"""Memory and state analysis for the comparative experiment.

Usage (from the project root):
    python3 tools/analyse_memory.py results/benchmark/final/20261205_140448_9d68ee

Reads the recorded Benchmark trials (no Webots needed) and measures how each
controller carries the floor cue from the marker to the junction. Every
measure uses the same stretch of corridor: from the far edge of the marker
to the end of the corridor side walls (robot centre between the two Z values
below, taken from the wall and marker boxes in worlds/tmaze_benchmark.wbt).

  ER   mean left (ps5) and right (ps2) side reading, per maze (baseline):
       which wall the robot keeps close to.
  ER   memory span of the hidden state: the recorded Maze B inputs are fed
       again to the evolved network (open loop), once as recorded and once
       with the marker erased from the ground readings. The span is the
       number of 32 ms steps after the marker until the two hidden states
       stay within 0.05 of each other.
  BBR  how often the wall-follow side choice (right vs left proximity, as in
       WallFollowBehavior) flips per second, baseline vs sensor noise, and
       the median size of that right-left difference at baseline.
  NR   mean and minimum memory-cell (M) firing rate, per maze (baseline).
  ER   share of trial time in wall contact (baseline, both mazes).

Writes <run>/analysis/memory_analysis.json and prints a summary.
Uses only numpy and the standard library.
"""
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "libraries"))
from er.network import RecurrentController  # noqa: E402

# Corridor after the marker (robot centre Z, m); the robot drives towards -Z.
MARKER_FAR_EDGE_Z = 0.193 - 0.08 / 2      # Mark box: centre Z 0.193, size 0.08
SIDE_WALLS_END_Z = 0.181 - 0.50 / 2       # right side wall ends first (Z -0.069)
CUE_THRESHOLD = 0.5                        # ground reading below this = black marker
DT = 0.032                                 # control step, s
SPAN_TOLERANCE = 0.05                      # hidden-state difference counted as "same"
# Sensor order in the logs: gs0-gs2, then ps0-ps7.
GS = slice(0, 3)
PS = {i: 3 + i for i in range(8)}


def load_trials(run, controller, maze, condition):
    """All recorded trials of one controller, maze and condition, in repeat order."""
    paths = sorted(Path(run).glob(f"{controller}_{maze}_{condition}_*.json.gz"))
    if not paths:
        raise FileNotFoundError(f"No {controller} {maze} {condition} trials in {run}")
    trials = []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            trials.append(json.load(stream))
    return trials


def corridor_steps(trial):
    """Indices of control steps with the robot between the marker and the junction.

    telemetry[i] and trajectory[i] are recorded at the same time step.
    """
    return [i for i, point in enumerate(trial["trajectory"][:len(trial["telemetry"])])
            if SIDE_WALLS_END_Z < point["z"] < MARKER_FAR_EDGE_Z]


def readings(trial, key="sensors"):
    """Telemetry sensor array (steps x 11): 'sensors' (true) or 'network_inputs' (with noise)."""
    return np.array([step[key] for step in trial["telemetry"]])


# --------------------------------------------------------------------- ER
def er_side_readings(run):
    """Mean ps5 (left) and ps2 (right) in the corridor after the marker, baseline."""
    result = {}
    for maze in ("A", "B"):
        left, right = [], []
        for trial in load_trials(run, "ER", maze, "baseline"):
            values = readings(trial)[corridor_steps(trial)]
            left.extend(values[:, PS[5]])
            right.extend(values[:, PS[2]])
        result[maze] = {"ps5_left_mean": float(np.mean(left)), "ps2_right_mean": float(np.mean(right)),
                        "samples": len(left)}
    return result


def replay_hidden(genes, hidden_size, inputs):
    """Hidden state after every step when `inputs` are fed to a fresh network (open loop)."""
    network = RecurrentController(genes, hidden_size)
    states = []
    for sensors in inputs:
        network.step(sensors)
        states.append(network.state.copy())
    return np.array(states)


def er_memory_span(run, model_path):
    """Steps after the marker until erasing the marker no longer changes the hidden state."""
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    genes, hidden_size = model["genes"], model["hidden_size"]
    spans = []
    for trial in load_trials(run, "ER", "B", "baseline"):
        inputs = readings(trial, "network_inputs")
        recorded = np.array([step["hidden"] for step in trial["telemetry"]])
        replayed = replay_hidden(genes, hidden_size, inputs)
        # Check that the open-loop replay reproduces the recorded network exactly.
        if np.max(np.abs(replayed - recorded)) > 1e-9:
            raise AssertionError("ER replay does not reproduce the recorded hidden state")
        on_marker = inputs[:, GS].min(axis=1) < CUE_THRESHOLD
        if not on_marker.any():
            raise AssertionError("Maze B trial without a marker reading")
        # Erase the cue: replace the ground readings over the marker with this
        # trial's median white-floor reading.
        erased = inputs.copy()
        erased[on_marker, GS] = np.median(inputs[~on_marker][:, GS], axis=0)
        difference = np.max(np.abs(replay_hidden(genes, hidden_size, erased) - replayed), axis=1)
        last_marker = int(np.flatnonzero(on_marker)[-1])
        after = difference[last_marker + 1:]
        # First step from which the difference stays within the tolerance.
        outside = np.flatnonzero(after >= SPAN_TOLERANCE)
        spans.append(int(outside[-1] + 1) if outside.size else 0)
    # Leak-only bound from the evolved update rates: (1 - alpha)^n < tolerance.
    alpha = RecurrentController(genes, hidden_size).alpha
    leak_steps = [math.ceil(math.log(SPAN_TOLERANCE) / math.log(1 - a)) for a in alpha]
    return {"span_steps_per_trial": spans, "span_steps_max": max(spans),
            "span_seconds_max": max(spans) * DT, "tolerance": SPAN_TOLERANCE,
            "alpha": [float(a) for a in alpha], "leak_only_steps_max": max(leak_steps)}


def er_contact_share(run):
    """Wall-contact time as a share of trial time, baseline, both mazes (ratio of totals)."""
    trials = load_trials(run, "ER", "A", "baseline") + load_trials(run, "ER", "B", "baseline")
    contact = sum(t["contact_time_s"] for t in trials)
    duration = sum(t["elapsed_s"] for t in trials)
    return {"contact_share": contact / duration, "trials": len(trials)}


# --------------------------------------------------------------------- BBR
def side_difference(values):
    """Right minus left proximity, weighted as in WallFollowBehavior (subsumption.py)."""
    right = values[:, PS[2]] + 0.8 * values[:, PS[1]]
    left = values[:, PS[5]] + 0.8 * values[:, PS[6]]
    return right - left


def bbr_side_choice(run, noise_std):
    """Flips per second of the wall-follow side choice, and the size of the difference."""
    result = {}
    for condition in ("baseline", "sensor_noise"):
        flips, seconds, per_maze = 0, 0.0, {}
        for maze in ("A", "B"):
            maze_flips, maze_seconds = 0, 0.0
            for trial in load_trials(run, "BBR", maze, condition):
                # What the controller saw (noisy in the sensor_noise condition).
                values = readings(trial, "network_inputs")[corridor_steps(trial)]
                choice = side_difference(values) > 0
                maze_flips += int(np.count_nonzero(choice[1:] != choice[:-1]))
                maze_seconds += len(values) * DT
            per_maze[maze] = maze_flips / maze_seconds
            flips, seconds = flips + maze_flips, seconds + maze_seconds
        result[condition] = {"flips_per_second": flips / seconds, "flips_per_second_by_maze": per_maze}
    margins = []
    for maze in ("A", "B"):
        for trial in load_trials(run, "BBR", maze, "baseline"):
            margins.extend(np.abs(side_difference(readings(trial)[corridor_steps(trial)])))
    result["baseline_median_abs_difference"] = float(np.median(margins))
    # SD of the noise on that difference: sigma * sqrt(1 + 0.8^2 + 1 + 0.8^2).
    result["noise_sd_of_difference"] = noise_std * math.sqrt(2 * (1 + 0.8 ** 2))
    return result


# --------------------------------------------------------------------- NR
def nr_memory_rate(run):
    """Memory-cell (M) firing rate in the corridor after the marker, baseline."""
    result = {}
    for maze in ("A", "B"):
        rates = []
        for trial in load_trials(run, "NR", maze, "baseline"):
            rates.extend(trial["telemetry"][i]["neural"]["rate_hz"][0] for i in corridor_steps(trial))
        result[maze] = {"mean_hz": float(np.mean(rates)), "min_hz": float(np.min(rates))}
    return result


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    config = json.loads((ROOT / "config/benchmark.json").read_text(encoding="utf-8"))
    results = {
        "run": run.as_posix(),
        "corridor_z_m": [SIDE_WALLS_END_Z, MARKER_FAR_EDGE_Z],
        "er_side_readings": er_side_readings(run),
        "er_memory_span": er_memory_span(run, ROOT / config["er_model"]),
        "er_contact_share": er_contact_share(run),
        "bbr_side_choice": bbr_side_choice(run, config["conditions"]["sensor_noise"]),
        "nr_memory_rate": nr_memory_rate(run),
    }
    out = run / "analysis" / "memory_analysis.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    er, span, bbr, nr = (results["er_side_readings"], results["er_memory_span"],
                         results["bbr_side_choice"], results["nr_memory_rate"])
    print(f"Corridor after the marker: robot centre Z {SIDE_WALLS_END_Z:.3f} to {MARKER_FAR_EDGE_Z:.3f} m")
    for maze in ("A", "B"):
        print(f"ER  Maze {maze}: mean ps5 (left) {er[maze]['ps5_left_mean']:.2f}, "
              f"ps2 (right) {er[maze]['ps2_right_mean']:.2f}")
    print(f"ER  hidden-state memory span after the marker: <= {span['span_steps_max']} steps "
          f"({span['span_seconds_max']:.2f} s); leak alone: <= {span['leak_only_steps_max']} steps")
    print(f"ER  wall contact: {results['er_contact_share']['contact_share']:.0%} of trial time (baseline)")
    print(f"BBR side-choice flips: baseline {bbr['baseline']['flips_per_second']:.2f}/s, "
          f"noise {bbr['sensor_noise']['flips_per_second']:.2f}/s")
    print(f"BBR median |right - left| at baseline: {bbr['baseline_median_abs_difference']:.3f} "
          f"(noise SD of the difference: {bbr['noise_sd_of_difference']:.3f})")
    for maze in ("A", "B"):
        print(f"NR  Maze {maze}: memory cell mean {nr[maze]['mean_hz']:.0f} Hz, min {nr[maze]['min_hz']:.0f} Hz")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
