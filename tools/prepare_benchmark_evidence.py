
"""Organise recorded Benchmark evidence for reproducible experiment reporting.

Usage (from the project root):
    python3 tools/prepare_benchmark_evidence.py results/benchmark/final/20261205_140448_9d68ee

Checks that the result files used for reporting (ER, NR, BBR and Benchmark
tables and figures) exist, and writes the list to docs/benchmark/evidence_index.md.
"""

from pathlib import Path
from statistics import mean, stdev
import csv
import json
import sys


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    """Read an existing JSON evidence file."""

    return json.loads(path.read_text())


def relative_path(path):
    """Return a portable path relative to the project."""

    return path.relative_to(ROOT).as_posix()


def find_evidence(folder, extensions):
    """Locate existing evidence files within a directory."""

    if not folder.exists():
        return []

    return sorted(
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
    )


def add_file(lines, path):
    """Add an existing file to the evidence index."""

    status = "FOUND" if path.is_file() else "MISSING"

    lines.append(
        f"- [{status}] {relative_path(path)}"
    )


def add_training_evidence(lines, folder):
    """Extract the recorded ER training measurements."""

    cost = read_json(folder / "training_cost.json")
    metadata = read_json(folder / "metadata.json")

    config = metadata["config"]

    with (folder / "history.csv").open(
        newline="", encoding="utf-8"
    ) as stream:

        history = list(csv.DictReader(stream))

    with (folder / "candidates.jsonl").open(
        encoding="utf-8"
    ) as stream:

        candidates = sum(
            1 for line in stream if line.strip()
        )

    assert len(history) == cost["completed_generations"]

    assert candidates == (
        config["population_size"]
        * cost["completed_generations"]
    )

    expected_trials = (
        candidates
        * 2
        * config["training_repeats"]
    )

    assert expected_trials == cost["trial_count"]

    best = max(
        history,
        key=lambda row: float(row["best"])
    )

    lines.extend([
        "",
        "## ER training evidence",
        "",
        f"- Seed: {config['seed']}",
        f"- Population: {config['population_size']}",
        f"- Generations: {cost['completed_generations']}",
        f"- Candidate evaluations: {candidates}",
        f"- Navigation trials: {cost['trial_count']}",
        f"- Wall-clock seconds: {cost['wall_seconds']}",
        f"- Simulated navigation seconds: "
        f"{cost['navigation_sim_seconds']}",
        f"- Highest recorded generation fitness: "
        f"{float(best['best']):.6f}",
        f"- Generation index: {best['generation']}",
        f"- Hidden units: {config['hidden_size']}",
        f"- Training timing note: {cost['note']}",
        ""
    ])

    filenames = [
        "training_cost.json",
        "metadata.json",
        "history.csv",
        "candidates.jsonl",
        "best_model.json",
        "evaluation.json",
        "report.md"
    ]

    for filename in filenames:
        add_file(lines, folder / filename)


def add_runtime_evidence(lines, trials):
    """Record measured runtime statistics separately."""

    lines.extend([
        "",
        "## Final controller runtime measurements",
        "",
        "| Controller | Maze | Condition | n | "
        "Mean update time (ms) | Sample SD (ms) |",
        "|---|---|---|---:|---:|---:|"
    ])

    for controller in ("BBR", "ER", "NR"):

        for maze in ("A", "B"):

            for condition in (
                "baseline", "sensor_noise"
            ):

                values = [
                    trial["controller_update_mean_ms"]
                    for trial in trials
                    if trial["controller"] == controller
                    and trial["maze"] == maze
                    and trial["condition"] == condition
                ]

                assert len(values) == 10

                lines.append(
                    f"| {controller} | {maze} | "
                    f"{condition} | {len(values)} | "
                    f"{mean(values):.6f} | "
                    f"{stdev(values):.6f} |"
                )


def add_controller_evidence(lines):
    """Index original implementation and architecture files."""

    lines.extend([
        "",
        "## Controller implementation evidence",
        ""
    ])

    source_files = [
        "controllers/epuck_bbr/epuck_bbr.py",
        "controllers/epuck_bbr/subsumption.py",
        "libraries/er/network.py",
        "nr.py",
        "evaluation/controller_adapter.py",
        "controllers/epuck_benchmark/epuck_benchmark.py",
        "controllers/supervisor_benchmark/supervisor_benchmark.py",
        "worlds/tmaze_benchmark.wbt",
        "config/benchmark.json",
        "config/er.json",
        "config/nr.json",
        "tests/test_benchmark.py",
        "tools/validate_benchmark.py",
        "tools/analyse_benchmark.py",
        "tools/plot_benchmark.py"
    ]

    for filename in source_files:
        add_file(lines, ROOT / filename)

    for controller in ("bbr", "er", "nr"):

        lines.extend([
            "",
            f"### {controller.upper()} existing figures",
            ""
        ])

        folders = [
            ROOT / "results" / controller,
            ROOT / "docs"
        ]

        for folder in folders:

            files = find_evidence(
                folder,
                {".png", ".svg", ".pdf", ".jpg"}
            )

            for path in files:

                if (
                    folder.name == "docs"
                    and controller not in str(
                        path.relative_to(folder)
                    ).lower()
                    and f"task{('bbr', 'er', 'nr').index(controller) + 1}"
                    not in str(path.relative_to(folder)).lower()
                ):
                    continue

                add_file(lines, path)


def prepare_evidence(run):
    """Create a factual index of existing experimental evidence."""

    summary = read_json(run / "summary.json")

    assert summary["purpose"] == "final evaluation"

    config = summary["config"]
    trials = summary["trials"]

    assert len(trials) == 120

    er_folder = (
        ROOT / config["er_model"]
    ).parent

    lines = [
        "# Benchmark evidence index",
        "",
        "Working reference for reproducible experiment reporting.",
        "",
        "## Final experimental dataset",
        "",
        f"- Run: {relative_path(run)}",
        f"- Trials: {len(trials)}",
        f"- Successes: {sum(t['success'] for t in trials)}",
        f"- Wrong turns: "
        f"{sum(t['wrong_turn'] for t in trials)}",
        f"- Controllers: {', '.join(config['controllers'])}",
        f"- Mazes: {', '.join(config['mazes'])}",
        f"- Repetitions: {config['final_repeats']}",
        f"- Control interval: {config['time_step_ms']} ms",
        f"- Nominal time limit: {config['trial_seconds']} s",
        f"- Wheel-speed bound: "
        f"{config['max_wheel_speed']} rad/s",
        f"- First seed: {config['seed']}",
        f"- Last seed: "
        f"{config['seed'] + config['final_repeats'] - 1}",
        f"- Conditions: {config['conditions']}",
        "",
        "## Final comparison tables",
        ""
    ]

    add_file(lines, run / "summary.json")

    for filename in (
        "all_trials.csv",
        "comparison_by_maze.csv",
        "comparison_by_controller.csv"
    ):

        add_file(lines, run / "analysis" / filename)

    lines.extend([
        "",
        "## Final comparison figures",
        ""
    ])

    figures = find_evidence(
        run / "analysis" / "figures",
        {".png", ".pdf"}
    )

    assert len(figures) == 34

    for figure in figures:
        add_file(lines, figure)

    add_training_evidence(lines, er_folder)

    add_runtime_evidence(lines, trials)

    add_controller_evidence(lines)

    lines.extend([
        "",
        "## Verification evidence",
        ""
    ])

    add_file(
        lines,
        ROOT / "docs/benchmark/analysis_verification.txt"
    )

    output = ROOT / "docs/benchmark/evidence_index.md"

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    output.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    missing = sum(
        line.startswith("- [MISSING]")
        for line in lines
    )

    print("ER training records: verified")
    print("Final experimental trials: 120")
    print("Final comparison figures: 34")
    print(f"Missing indexed files: {missing}")
    print(f"Evidence index: {relative_path(output)}")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python3 tools/prepare_benchmark_evidence.py RUN_FOLDER"
        )

    prepare_evidence(Path(sys.argv[1]).resolve())
