"""Generate statistical comparison tables from Benchmark results.

Usage (from the project root):
    python3 tools/analyse_benchmark.py results/benchmark/final/20261205_140448_9d68ee

Reads summary.json in the run folder and writes, to <run>/analysis/:
    all_trials.csv                one row per trial
    comparison_by_maze.csv        mean and SD per controller x maze x condition
    comparison_by_controller.csv  both mazes pooled, per controller x condition
Run tools/validate_benchmark.py on the folder first; tools/plot_benchmark.py draws
the figures from these tables.
"""

from pathlib import Path
from statistics import mean, stdev
import csv
import json
import sys


METRICS = [
    "wall_contacts",
    "contact_time_s",
    "path_length_m",
    "wheel_effort_rad",
    "controller_update_mean_ms"
]


def calculate_statistics(values):
    """Calculate the mean and sample standard deviation."""

    if not values:
        return "", ""

    average = mean(values)

    deviation = (
        stdev(values) if len(values) > 1 else ""
    )

    return average, deviation


def add_statistics(row, name, values):
    """Add the sample count, mean and deviation to a row."""

    average, deviation = calculate_statistics(values)

    row[f"{name}_n"] = len(values)
    row[f"{name}_mean"] = average
    row[f"{name}_std"] = deviation


def summarise_group(trials, controller, maze, condition):
    """Calculate statistics for one experimental group."""

    successful = [
        t for t in trials if t["success"]
    ]

    total = len(trials)

    if total == 0:
        raise ValueError("Experimental group is empty")

    wrong_turns = sum(
        t["wrong_turn"] for t in trials
    )

    row = {
        "controller": controller,
        "maze": maze,
        "condition": condition,
        "trials": total,
        "successes": len(successful),
        "failures": total - len(successful),
        "wrong_turns": wrong_turns,
        "success_rate_pct": 100 * len(successful) / total,
        "wrong_turn_rate_pct": 100 * wrong_turns / total
    }

    # Completion time is calculated using successful trials only.
    add_statistics(
        row,
        "completion_time_s",
        [t["elapsed_s"] for t in successful]
    )

    # Trial duration includes successes and failures.
    add_statistics(
        row,
        "trial_duration_s",
        [t["elapsed_s"] for t in trials]
    )

    # Calculate performance across all trials.
    for metric in METRICS:
        add_statistics(
            row,
            metric,
            [t[metric] for t in trials]
        )

    # Compare distance and effort for successful trials separately.
    for metric in ("path_length_m", "wheel_effort_rad"):
        add_statistics(
            row,
            f"successful_{metric}",
            [t[metric] for t in successful]
        )

    return row


def write_csv(path, rows):
    """Write a collection of records to a CSV file."""

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def analyse_run(folder):
    """Generate comparison tables for the final experimental run."""

    summary = json.loads(
        (folder / "summary.json").read_text()
    )

    config = summary["config"]
    trials = summary["trials"]

    if summary["purpose"] != "final evaluation":
        raise ValueError("Select a final evaluation folder")

    controllers = config["controllers"]
    mazes = config["mazes"]
    conditions = config["conditions"]
    repeats = config["final_repeats"]

    expected = {
        (controller, maze, condition, repeat)
        for controller in controllers
        for maze in mazes
        for condition in conditions
        for repeat in range(repeats)
    }

    actual = {
        (t["controller"], t["maze"],
         t["condition"], t["repeat"])
        for t in trials
    }

    if actual != expected or len(trials) != len(expected):
        raise ValueError("Incomplete or duplicate trial records")

    # Create a separate analysis folder.
    output = folder / "analysis"
    output.mkdir(exist_ok=True)

    # Table 1: Export every individual trial.
    write_csv(
        output / "all_trials.csv",
        trials
    )

    # Table 2: Compare each controller, maze and condition.
    detailed = []

    for controller in controllers:

        for maze in mazes:

            for condition in conditions:

                group = [
                    t for t in trials
                    if t["controller"] == controller
                    and t["maze"] == maze
                    and t["condition"] == condition
                ]

                detailed.append(
                    summarise_group(
                        group, controller, maze, condition
                    )
                )

    write_csv(
        output / "comparison_by_maze.csv",
        detailed
    )

    # Table 3: Compare controllers across both mazes.
    combined = []

    for controller in controllers:

        for condition in conditions:

            group = [
                t for t in trials
                if t["controller"] == controller
                and t["condition"] == condition
            ]

            combined.append(
                summarise_group(
                    group, controller, "Both", condition
                )
            )

    write_csv(
        output / "comparison_by_controller.csv",
        combined
    )

    # Print the experimental coverage and outcome counts.
    print(f"Total trials: {len(trials)}")
    print(f"Successful trials: {sum(t['success'] for t in trials)}")
    print(f"Wrong turns: {sum(t['wrong_turn'] for t in trials)}")

    print()
    print("Statistical tables generated successfully.")
    print(f"Output: {output}")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python3 tools/analyse_benchmark.py RUN_FOLDER"
        )

    analyse_run(Path(sys.argv[1]))
