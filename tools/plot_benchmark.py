"""Generate comparison figures from Benchmark experimental results.

Usage (from the project root, after tools/analyse_benchmark.py):
    python3 tools/plot_benchmark.py results/benchmark/final/20261205_140448_9d68ee

Reads <run>/analysis/*.csv and the trial recordings, and writes PNG and PDF
figures (success rate, completion time, robustness, performance metrics,
trajectories) to <run>/analysis/figures/.
"""

from pathlib import Path
import csv
import gzip
import json
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


CONTROLLERS = ["BBR", "ER", "NR"]
MAZES = ["A", "B"]

CONDITIONS = {
    "baseline": "Baseline",
    "sensor_noise": "Sensor noise"
}


def load_csv(path):
    """Load the statistical comparison table."""

    with path.open(
        "r", newline="", encoding="utf-8"
    ) as stream:

        return list(csv.DictReader(stream))


def find_result(rows, controller, maze, condition):
    """Find the statistics for one experimental group."""

    for row in rows:

        if (
            row["controller"] == controller
            and row["maze"] == maze
            and row["condition"] == condition
        ):
            return row

    raise ValueError(
        f"Missing result: {controller}, {maze}, {condition}"
    )


def save_figure(fig, output, filename):
    """Save a figure in high-resolution PNG and PDF formats."""

    fig.tight_layout()

    fig.savefig(
        output / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        output / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated: {filename}.png and .pdf")


def plot_rate(rows, output, metric, title, filename):
    """Compare experimental rates across controllers and mazes."""

    fig, ax = plt.subplots(figsize=(10, 5))

    groups = [
        (controller, maze)
        for controller in CONTROLLERS
        for maze in MAZES
    ]

    labels = [
        f"{controller}\nMaze {maze}"
        for controller, maze in groups
    ]

    positions = np.arange(len(groups))
    width = 0.35

    for index, (condition, label) in enumerate(
        CONDITIONS.items()
    ):

        values = [
            float(
                find_result(
                    rows, controller, maze, condition
                )[metric]
            )
            for controller, maze in groups
        ]

        offset = (index - 0.5) * width

        bars = ax.bar(
            positions + offset,
            values,
            width,
            label=label,
            edgecolor="black",
            linewidth=0.5
        )

        ax.bar_label(
            bars,
            labels=[f"{value:.0f}%" for value in values],
            padding=3,
            fontsize=9
        )

    ax.set_title(title)
    ax.set_ylabel("Percentage of trials (%)")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 115)

    ax.set_yticks(np.arange(0, 101, 20))

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    ax.text(
        0.5, -0.18,
        "10 trials per controller, maze and condition",
        transform=ax.transAxes,
        ha="center",
        fontsize=9
    )

    save_figure(fig, output, filename)


def plot_robustness(rows, output):
    """Compare success rates across both maze configurations."""

    fig, ax = plt.subplots(figsize=(8, 5))

    positions = np.arange(len(CONTROLLERS))
    width = 0.35

    for index, (condition, label) in enumerate(
        CONDITIONS.items()
    ):

        values = [
            float(
                find_result(
                    rows, controller, "Both", condition
                )["success_rate_pct"]
            )
            for controller in CONTROLLERS
        ]

        offset = (index - 0.5) * width

        bars = ax.bar(
            positions + offset,
            values,
            width,
            label=label,
            edgecolor="black",
            linewidth=0.5
        )

        ax.bar_label(
            bars,
            labels=[f"{value:.0f}%" for value in values],
            padding=3
        )

    ax.set_title("Robustness Comparison Across Both Mazes")
    ax.set_ylabel("Success rate (%)")
    ax.set_xticks(positions)
    ax.set_xticklabels(CONTROLLERS)
    ax.set_ylim(0, 115)

    ax.set_yticks(np.arange(0, 101, 20))

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    ax.text(
        0.5, -0.12,
        "20 trials per controller and condition",
        transform=ax.transAxes,
        ha="center",
        fontsize=9
    )

    save_figure(fig, output, "robustness_comparison")


def plot_metric(rows, output, metric, title, ylabel,
                filename, successful_only=False):
    """Compare mean performance and sample standard deviation."""

    fig, ax = plt.subplots(figsize=(10, 5))

    groups = [
        (controller, maze)
        for controller in CONTROLLERS
        for maze in MAZES
    ]

    labels = [
        f"{controller}\nMaze {maze}"
        for controller, maze in groups
    ]

    positions = np.arange(len(groups))
    width = 0.35

    for index, (condition, label) in enumerate(
        CONDITIONS.items()
    ):

        records = [
            find_result(
                rows, controller, maze, condition
            )
            for controller, maze in groups
        ]

        averages = [
            float(row[f"{metric}_mean"])
            if row[f"{metric}_mean"] != ""
            else np.nan
            for row in records
        ]

        deviations = [
            float(row[f"{metric}_std"])
            if row[f"{metric}_std"] != ""
            else 0.0
            for row in records
        ]

        counts = [
            int(row[f"{metric}_n"])
            for row in records
        ]

        offset = (index - 0.5) * width

        ax.bar(
            positions + offset,
            averages,
            width,
            yerr=deviations,
            capsize=4,
            label=label,
            edgecolor="black",
            linewidth=0.5
        )

        # Display reduced sample sizes where applicable.
        for x, average, deviation, count in zip(
            positions + offset,
            averages,
            deviations,
            counts
        ):

            if count != 10 and count > 0:

                ax.annotate(
                    f"n={count}",
                    (x, average + deviation),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8
                )

    ax.set_title(title)
    ax.set_ylabel(ylabel)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)

    ax.set_ylim(bottom=0)
    ax.margins(y=0.20)

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    if successful_only:
        description = (
            "Successful trials only; "
            "error bars show sample standard deviation"
        )
    else:
        description = (
            "All 10 trials per group; "
            "error bars show sample standard deviation"
        )

    ax.set_xlabel(description, fontsize=9)

    save_figure(fig, output, filename)


def plot_performance_metrics(rows, output):
    """Generate all remaining numerical comparison graphs."""

    specifications = [
        (
            "completion_time_s",
            "Successful Completion Time",
            "Time (s)",
            "completion_time",
            True
        ),
        (
            "wall_contacts",
            "Recorded Wall-Contact Episodes",
            "Contact episodes per trial",
            "wall_contacts",
            False
        ),
        (
            "contact_time_s",
            "Recorded Wall-Contact Duration",
            "Contact duration (s)",
            "contact_duration",
            False
        ),
        (
            "path_length_m",
            "Path Length Across All Trials",
            "Path length (m)",
            "path_length",
            False
        ),
        (
            "successful_path_length_m",
            "Successful-Trial Path Length",
            "Path length (m)",
            "successful_path_length",
            True
        ),
        (
            "wheel_effort_rad",
            "Wheel Effort Across All Trials",
            "Wheel-motion effort (rad)",
            "wheel_effort",
            False
        ),
        (
            "successful_wheel_effort_rad",
            "Successful-Trial Wheel Effort",
            "Wheel-motion effort (rad)",
            "successful_wheel_effort",
            True
        ),
        (
            "controller_update_mean_ms",
            "Controller Runtime Computational Cost",
            "Mean update time (ms)",
            "computational_cost",
            False
        )
    ]

    for specification in specifications:

        plot_metric(
            rows,
            output,
            *specification
        )


def load_trial(folder, entry):
    """Load one original compressed experimental recording."""

    filename = (
        f"{entry['controller']}_"
        f"{entry['maze']}_"
        f"{entry['condition']}_"
        f"{entry['repeat']:02}.json.gz"
    )

    with gzip.open(
        folder / filename,
        "rt",
        encoding="utf-8"
    ) as stream:

        return json.load(stream)


def plot_paths(folder, output, entries, title, filename):
    """Plot actual robot trajectories from saved Webots data."""

    fig, ax = plt.subplots(figsize=(7, 7))

    for entry in entries:

        trial = load_trial(folder, entry)

        trajectory = trial["trajectory"]

        x = [
            point["x"]
            for point in trajectory
        ]

        z = [
            point["z"]
            for point in trajectory
        ]

        outcome = (
            "Success"
            if entry["success"]
            else entry["reason"].replace("_", " ")
        )

        label = (
            f"{entry['controller']} | "
            f"{outcome} | "
            f"Seed {entry['seed']}"
        )

        line, = ax.plot(
            x,
            z,
            linewidth=1.8,
            label=label
        )

        # A circle identifies the starting position.
        ax.scatter(
            x[0],
            z[0],
            marker="o",
            color=line.get_color(),
            s=45,
            zorder=5
        )

        # An X identifies the final position.
        ax.scatter(
            x[-1],
            z[-1],
            marker="X",
            color=line.get_color(),
            s=75,
            zorder=5
        )

    ax.set_title(title)

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Z position (m)")

    # Keep identical axes across every trajectory figure.
    ax.set_xlim(-0.45, 0.45)
    ax.set_ylim(0.45, -0.45)

    ax.set_aspect("equal")

    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", fontsize=8)

    ax.text(
        0.5,
        -0.10,
        "Circle = starting position | X = final position",
        transform=ax.transAxes,
        ha="center",
        fontsize=9
    )

    save_figure(fig, output, filename)


def plot_trajectories(folder, output):
    """Generate representative trajectory comparisons."""

    summary = json.loads(
        (folder / "summary.json").read_text()
    )

    trials = summary["trials"]

    # Use repeat zero consistently for all three controllers.
    for maze in MAZES:

        for condition, label in CONDITIONS.items():

            entries = [
                trial
                for trial in trials
                if trial["maze"] == maze
                and trial["condition"] == condition
                and trial["repeat"] == 0
            ]

            if len(entries) != len(CONTROLLERS):
                raise ValueError(
                    "Missing representative trials"
                )

            plot_paths(
                folder,
                output,
                entries,
                f"Maze {maze} - {label} Trajectories",
                f"trajectory_{maze}_{condition}"
            )

    # Show both outcomes for BBR under noisy conditions.
    for maze in MAZES:

        candidates = sorted(
            [
                trial for trial in trials
                if trial["controller"] == "BBR"
                and trial["maze"] == maze
                and trial["condition"] == "sensor_noise"
            ],
            key=lambda trial: trial["repeat"]
        )

        successful = next(
            (
                trial for trial in candidates
                if trial["success"]
            ),
            None
        )

        failed = next(
            (
                trial for trial in candidates
                if trial["wrong_turn"]
            ),
            None
        )

        if successful is not None and failed is not None:

            plot_paths(
                folder,
                output,
                [successful, failed],
                f"BBR Maze {maze} - Noisy Trial Outcomes",
                f"trajectory_BBR_{maze}_outcomes"
            )

def plot_run(folder):
    """Generate figures from the final statistical tables."""

    analysis = folder / "analysis"

    output = analysis / "figures"
    output.mkdir(parents=True, exist_ok=True)

    detailed = load_csv(
        analysis / "comparison_by_maze.csv"
    )

    combined = load_csv(
        analysis / "comparison_by_controller.csv"
    )

    plot_rate(
        detailed,
        output,
        "success_rate_pct",
        "Navigation Success Rate",
        "success_rate"
    )

    plot_rate(
        detailed,
        output,
        "wrong_turn_rate_pct",
        "Wrong-Turn Rate",
        "wrong_turn_rate"
    )

    plot_robustness(combined, output)

    plot_performance_metrics(detailed, output)

    plot_trajectories(folder, output)

    print()
    print("All comparison figures generated successfully.")
    print(f"Output: {output}")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python3 tools/plot_benchmark.py RUN_FOLDER"
        )

    plot_run(Path(sys.argv[1]))
