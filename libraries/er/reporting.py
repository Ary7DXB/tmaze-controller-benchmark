"""Generate a factual summary from saved Webots measurements, without plotting dependencies."""
import csv
import json
from pathlib import Path


def generate_report(run_dir):
    """Write evaluation.csv (one row per trial) and report.md (results table) from evaluation.json."""
    run_dir = Path(run_dir)
    data = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    scalar_rows = [{k: v for k, v in row.items() if k not in ("trajectory", "telemetry", "final_position")}
                   for row in data["trials"]]
    with (run_dir / "evaluation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scalar_rows[0]))
        writer.writeheader()
        writer.writerows(scalar_rows)
    lines = ["# ER measured evaluation", "",
             "These measurements come from the frozen evolved controller in Webots. "
             "Success means entering the configured correct reward region; it does not require autonomous stopping.", "",
             "| Condition | Maze | Trials | Success | Wrong turn | Completion seconds (successful trials only) | Mean wall-contact episodes | Mean wall-contact time s (% of trial) | Mean path metres |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for condition, mazes in data["summary"].items():
        for maze, s in mazes.items():
            completion = "N/A (no successes)" if s["completion_time_mean_s"] is None else f"{s['completion_time_mean_s']:.3f} +/- {s['completion_time_std_s']:.3f}"
            rows = [t for t in data["trials"] if t["condition"] == condition and t["maze"] == maze]
            # Share of each trial spent touching a wall; one long scrape counts as a single episode.
            share = sum(t["contact_time_s"] / t["elapsed_s"] for t in rows if t["elapsed_s"] > 0) / len(rows)
            contact = f"{s['contact_time_s_mean']:.2f} ({share:.0%})"
            lines.append(f"| {condition} | {maze} | {s['n']} | {s['success_rate']:.1%} | {s['wrong_turn_rate']:.1%} | {completion} | {s['wall_contacts_mean']:.2f} | {contact} | {s['path_length_m_mean']:.3f} |")
    lines += ["", "Standard deviations use the population convention (ddof=0). "
              "Wall-contact episodes count uninterrupted contact intervals, so a long scrape counts once; contact time shows how long the robot touched a wall. "
              "Full variability and commanded wheel effort are in evaluation.json. "
              "Failed trials are excluded from completion-time means, but included in success rates and other metrics.", "",
              "Generate figures with `python tools/plot_er.py <run-directory>` from the project root. "
              "Discuss failures and variability as measured; a completed search does not guarantee that both mazes were solved.", ""]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
