"""Offline experiment figures from Webots logs. matplotlib is used only for reporting.

Usage (from the project root):
    python3 tools/plot_er.py results/er/seed2026_20261119_001534_30bfe9

Reads history.csv and evaluation.json in the ER run folder and writes PNG and
SVG figures (fitness progression, maze performance, trajectories, controller
traces) to <run>/figures/.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def plot_run(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    run = Path(run)
    data = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    out = run / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=200, bbox_inches="tight")
        fig.savefig(out / (name + ".svg"), bbox_inches="tight")
        plt.close(fig)

    history_file = run / "history.csv"
    if history_file.exists():
        with history_file.open(encoding="utf-8") as stream:
            history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        if history:
            x = np.array([h["generation"] + 1 for h in history])
            mean = np.array([h["mean"] for h in history])
            std = np.array([h["std"] for h in history])
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.fill_between(x, mean - std, mean + std, alpha=0.18, color="#2563eb", label="Population mean +/- 1 SD")
            ax.plot(x, mean, color="#2563eb", label="Population mean")
            ax.plot(x, [h["best"] for h in history], color="#059669", label="Generation best")
            ax.plot(x, [h["worst"] for h in history], color="#64748b", linestyle=":", label="Generation worst")
            ax.set(xlabel="Generation", ylabel="Fitness (equal-maze / worst-maze aggregate)", title="Evolution measured in Webots")
            ax.grid(alpha=0.2)
            ax.legend()
            save(fig, "fitness_progression")
    conditions = list(data["summary"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, maze in enumerate(("A", "B")):
        ys = [data["summary"][c][maze]["success_rate"] for c in conditions]
        bars = ax.bar(np.arange(len(conditions)) + (i - 0.5) * 0.35, ys, width=0.35, label=f"Maze {maze}")
        for bar, c, y in zip(bars, conditions, ys):
            ax.text(bar.get_x() + bar.get_width() / 2, y + 0.025,
                    f"{y:.0%}\nn={data['summary'][c][maze]['n']}", ha="center", fontsize=9)
    ax.set(xticks=np.arange(len(conditions)), xticklabels=conditions, ylim=(0, 1.2),
           ylabel="Success rate", title="Frozen controller on both maze configurations")
    ax.legend()
    save(fig, "maze_performance")

    # Use first baseline trial, regardless of outcome: no cherry-picking successful paths.
    selected = [next(t for t in data["trials"] if t["maze"] == m and t["condition"] == "baseline") for m in ("A", "B")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 7))
    for ax, trial in zip(axes, selected):
        # Exact top-down boxes from the supplied world (centre x,z and size x,z).
        walls = [(-.002842, -.242401, .9, .06), (-.432842, -.002401, .03, .9),
                 (.437158, -.002401, .03, .9), (.087, .181, .05, .5),
                 (-.07, .173, .05, .5), (-.002842, .437599, .9, .03),
                 (-.244, -.082401, .4, .05), (.261, -.082401, .4, .05)]
        for x, z, w, h in walls:
            ax.add_patch(Rectangle((x - w / 2, z - h / 2), w, h, facecolor="#fecaca", edgecolor="#dc2626"))
        if trial["maze"] == "B":
            ax.add_patch(Rectangle((-.045, .153), .11, .08, color="#1f2937"))
        target_x = -.417842 if trial["maze"] == "A" else .28
        ax.add_patch(Rectangle((target_x, -.212401), .137842 if trial["maze"] == "A" else .142158,
                               .105, color="#bbf7d0", alpha=.7))
        trajectory = trial["trajectory"]
        ax.plot([p["x"] for p in trajectory], [p["z"] for p in trajectory], color="#2563eb", linewidth=1.8)
        for p, marker, color in ((trajectory[0], "o", "#059669"), (trajectory[-1], "*", "#dc2626")):
            ax.scatter(p["x"], p["z"], marker=marker, color=color, s=70, zorder=5)
        ax.set(xlim=(-.46, .46), ylim=(.46, -.29), xlabel="World X (m)", ylabel="World Z (m)",
               title=f"Maze {trial['maze']}: {trial['reason']}\n{trial['elapsed_s']:.3f} s")
        ax.set_aspect("equal")
    fig.suptitle("First baseline trial of each maze")
    fig.tight_layout()
    save(fig, "trajectories")

    for trial in selected:
        telemetry = trial["telemetry"]
        if not telemetry:
            continue
        ts = [s["time_s"] for s in telemetry]
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        axes[0].plot(ts, [s["sensors"][1] for s in telemetry], color="#334155", label="Centre ground gs1")
        axes[0].set(ylabel="Reflectance [0, 1]")
        axes[0].legend()
        axes[1].plot(ts, np.array([s["hidden"] for s in telemetry]))
        axes[1].set(ylabel="Recurrent hidden state")
        axes[2].plot(ts, [s["wheels"][0] for s in telemetry], label="Left wheel")
        axes[2].plot(ts, [s["wheels"][1] for s in telemetry], label="Right wheel")
        axes[2].set(xlabel="Trial time (s)", ylabel="Command (rad/s)")
        axes[2].legend()
        fig.suptitle(f"Maze {trial['maze']} sensor, recurrent state and wheel commands")
        fig.tight_layout()
        save(fig, f"controller_trace_{trial['maze']}")
    print(f"Figures saved in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory")
    plot_run(parser.parse_args().run_directory)
