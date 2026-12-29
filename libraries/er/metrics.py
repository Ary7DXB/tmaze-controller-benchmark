"""Supervisor-only scoring; positions and maze labels never reach the neural network."""
import math
import numpy as np

# reference T-maze start pose, and the marker position for each maze (A: hidden under the
# floor, B: on the floor). The reward arms lie between ARM_Z_MIN and ARM_Z_MAX.
INITIAL_TRANSLATION = [0.007, 0.0, 0.35]
INITIAL_ROTATION = [-0.5, 0.5, 0.5, 2.09]
MARKER_POSITION = {"A": [0.01, -0.1, 0.193], "B": [0.01, -0.0249, 0.193]}
ARM_Z_MIN, ARM_Z_MAX = -0.212401, -0.107401


def outcome(maze, position):
    """Classify a position: success (correct reward arm), wrong_turn, out_of_bounds, or None."""
    x, y, z = position
    if not all(math.isfinite(v) for v in position):
        return "invalid_pose"
    if abs(x) > 0.46 or z < -0.46 or z > 0.46 or y < -0.03 or y > 0.10:
        return "out_of_bounds"
    if ARM_Z_MIN <= z <= ARM_Z_MAX:
        correct = (-0.417842 <= x <= -0.28) if maze == "A" else (0.28 <= x <= 0.422158)
        if correct:
            return "success"
        if (maze == "A" and x > 0.18) or (maze == "B" and x < -0.18):
            return "wrong_turn"
    return None


def progress(maze, x, z):
    """Shaped progress in [0, 1]: half for going down the stem, half for the correct arm."""
    # Two route stages avoid giving credit for cutting across walls toward a goal.
    stem = float(np.clip((0.35 - z) / (0.35 - ARM_Z_MAX), 0.0, 1.0))
    arm = 0.0
    if ARM_Z_MIN <= z <= ARM_Z_MAX:
        signed_x = -x if maze == "A" else x
        arm = float(np.clip(signed_x / 0.28, 0.0, 1.0))
    return 0.5 * stem + 0.5 * arm


def trial_fitness(result, limit):
    """Fitness of one trial: progress and success rewards minus failure, contact, time and effort penalties."""
    # Success dominates all shaped progress; one correct arm cannot mask the other.
    value = 30.0 * result["max_progress"]
    value += 100.0 if result["success"] else -20.0
    value -= 60.0 if result["wrong_turn"] else 0.0
    value -= 40.0 if result["reason"] in ("out_of_bounds", "invalid_pose") else 0.0
    value -= 20.0 * min(result["contact_time_s"] / limit, 1.0)
    value -= 2.0 * min(result["wall_contacts"], 10)
    value -= 5.0 * min(result["elapsed_s"] / limit, 1.0)
    value -= 2.0 * min(result["wheel_effort_rad"] / (6.0 * limit), 1.0)
    return float(value)


def summarize(trials):
    """Per condition and maze: success rate, wrong turns, time, contacts, path, effort, fitness."""
    summary = {}
    for condition in sorted({t["condition"] for t in trials}):
        summary[condition] = {}
        for maze in ("A", "B"):
            rows = [t for t in trials if t["condition"] == condition and t["maze"] == maze]
            if not rows:
                continue
            successes = [t["elapsed_s"] for t in rows if t["success"]]
            values = {
                "n": len(rows),
                "success_rate": float(np.mean([t["success"] for t in rows])),
                "wrong_turn_rate": float(np.mean([t["wrong_turn"] for t in rows])),
                "completion_time_mean_s": float(np.mean(successes)) if successes else None,
                "completion_time_std_s": float(np.std(successes)) if successes else None,
            }
            for key in ("wall_contacts", "contact_time_s", "path_length_m", "wheel_effort_rad", "fitness"):
                values[key + "_mean"] = float(np.mean([t[key] for t in rows]))
                values[key + "_std"] = float(np.std([t[key] for t in rows]))
            summary[condition][maze] = values
    return summary
