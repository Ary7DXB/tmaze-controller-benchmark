"""Technical figures for the T-maze controller benchmark.

Usage (from the project root):
    python3 tools/reporting/make_experiment_figures.py . experiment_figures
(general form: python3 make_experiment_figures.py <project-root> <output-dir>)

Figures generated from the controller definitions and recorded data:
  fig_maze_schematic.png   T-maze A and B from the world-file wall coordinates
  fig_epuck_sensors.png    e-puck top view: ps0-ps7, gs0-gs2, wheels
  fig_er_network.png       best evolved recurrent network (weights from best_model.json)
  fig_nr_architecture.png  five-cell LIF controller, as implemented in nr.py
  fig_bbr_subsumption.png  BBR layers, inhibition and suppression (subsumption.py, epuck_bbr.py)
  fig_er_fitness.png       ER fitness per generation (history.csv)
  fig_nr_memory.png        NR memory-cell rate, Maze A vs B, and Maze B with theta = 1.25 or
                           tau_m = 10 ms (NR study recordings, baseline, seed 2026)
  fig_trajectories.png     benchmark trajectories: baseline seed 2036 (thick) + 10 noisy trials (thin)

Only matplotlib/numpy are used. This is an offline reporting script: it is not part of
the Webots controllers.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np

plt.rcParams.update({"font.family": "Arial", "font.size": 18, "svg.fonttype": "none"})

INK = "#1F2A44"
WALL = "#8E9AAF"
REWARD = "#F2B134"
POS = "#B2182B"   # positive weight
NEG = "#2166AC"   # negative weight
MUTED = "#5B6577"

# ---------------------------------------------------------------- T-maze schematic
# (x_centre, z_centre, size_x, size_z) of every wall box in worlds/tmaze_benchmark.wbt
WALLS = [
    (-0.002842, -0.432401, 0.90, 0.03), (-0.002842, 0.437599, 0.90, 0.03),
    (-0.432842, -0.002401, 0.03, 0.90), (0.437158, -0.002401, 0.03, 0.90),
    (-0.002842, -0.242401, 0.90, 0.06),
    (0.087, 0.181, 0.05, 0.50), (-0.070, 0.173, 0.05, 0.50),
    (-0.244, -0.082401, 0.40, 0.05), (0.261, -0.082401, 0.40, 0.05),
]
MARK = (0.01, 0.193, 0.11, 0.08)
START = (0.007, 0.35)
ARM_Z = (-0.212401, -0.107401)
REWARD_X = {"A": (-0.417842, -0.28), "B": (0.28, 0.422158)}


def _box(ax, cx, cz, sx, sz, **kw):
    ax.add_patch(Rectangle((cx - sx / 2, cz - sz / 2), sx, sz, **kw))


def maze_schematic(out):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.4))
    for ax, maze in zip(axes, ("A", "B")):
        for w in WALLS:
            _box(ax, *w, color=WALL, lw=0)
        x0, x1 = REWARD_X[maze]
        ax.add_patch(Rectangle((x0, ARM_Z[0]), x1 - x0, ARM_Z[1] - ARM_Z[0],
                               color=REWARD, alpha=0.55, lw=0))
        ax.text((x0 + x1) / 2, (ARM_Z[0] + ARM_Z[1]) / 2, "reward", ha="center",
                va="center", fontsize=16, color=INK)
        if maze == "B":
            _box(ax, *MARK, color="black", lw=0)
        else:
            _box(ax, *MARK, fill=False, ec=MUTED, lw=1.5, ls=(0, (4, 3)))
        ax.add_patch(Circle(START, 0.037, color=INK))
        # correct route
        side = -1 if maze == "A" else 1
        ax.add_patch(FancyArrowPatch((START[0], START[1] - 0.06), (START[0], -0.15),
                                     connectionstyle="arc3", arrowstyle="-", lw=3,
                                     color=INK, ls=(0, (2, 2))))
        ax.add_patch(FancyArrowPatch((START[0], -0.155), (side * 0.25, -0.16),
                                     arrowstyle="-|>", mutation_scale=28, lw=3,
                                     color=INK, ls=(0, (2, 2))))
        ax.set_xlim(-0.45, 0.45)
        ax.set_ylim(0.455, -0.45)  # junction at top, start at bottom
        ax.set_aspect("equal")
        ax.axis("off")
        title = "Maze A: no marker\n→ turn LEFT" if maze == "A" else "Maze B: black marker\n→ turn RIGHT"
        ax.set_title(title, fontsize=18, color=INK, pad=4, linespacing=1.1)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.01, wspace=0.06)
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- e-puck sensors
# Webots e-puck proximity sensor yaw (rad, from +x with heading at +pi/2)
PS_YAW = [1.27, 0.77, 0.00, 5.21, 4.21, 3.14159, 2.37, 1.87]


def epuck_sensors(out):
    fig, ax = plt.subplots(figsize=(4.0, 4.4))
    body = Circle((0, 0), 1.0, fc="#E9EDF3", ec=INK, lw=2.5)
    ax.add_patch(body)
    for side in (-1, 1):
        ax.add_patch(FancyBboxPatch((side * 1.02 - 0.12, -0.62), 0.24, 0.5,
                                    boxstyle="round,pad=0.02", fc=INK, ec=INK, zorder=1))
    ax.text(-1.38, -0.72, "left\nwheel", ha="center", va="top", fontsize=16, color=INK)
    ax.text(1.38, -0.72, "right\nwheel", ha="center", va="top", fontsize=16, color=INK)
    for i, yaw in enumerate(PS_YAW):
        x, y = np.cos(yaw), np.sin(yaw)
        ax.add_patch(Circle((0.93 * x, 0.93 * y), 0.07, color=POS, zorder=3))
        ax.annotate("", xy=(1.28 * x, 1.28 * y), xytext=(1.0 * x, 1.0 * y),
                    arrowprops=dict(arrowstyle="-|>", color=POS, lw=2))
        ax.text(1.55 * x, 1.52 * y, f"ps{i}", ha="center", va="center", fontsize=18,
                color=POS, fontweight="bold")
    for j, gx in enumerate((-0.26, 0.0, 0.26)):
        ax.add_patch(Rectangle((gx - 0.08, 0.50), 0.16, 0.16, color="black"))
        ax.text(gx, 0.36, str(j), ha="center", va="center", fontsize=15, color=INK)
    ax.text(0, 0.16, "gs (ground)", ha="center", va="center", fontsize=15, color=INK)
    ax.annotate("heading", xy=(0, 0.02), xytext=(0, -0.5), ha="center", fontsize=16,
                color=MUTED, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=2))
    ax.set_xlim(-1.85, 1.85)
    ax.set_ylim(-1.45, 1.85)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- ER network
IN_LABELS = ["gs0", "gs1", "gs2"] + [f"ps{i}" for i in range(8)]


def decode_genes(genes, h=6):
    genes = np.asarray(genes, float)
    cur = 0

    def take(shape):
        nonlocal cur
        n = int(np.prod(shape))
        part = genes[cur:cur + n].reshape(shape)
        cur += n
        return part

    w_in, w_rec, b_h = take((h, 11)), take((h, h)), take((h,))
    w_out, b_out = take((2, h)), take((2,))
    alpha = 0.02 + 0.98 / (1 + np.exp(-np.clip(take((h,)), -60, 60)))
    assert cur == genes.size
    return w_in, w_rec, b_h, w_out, b_out, alpha


def er_network(model_path, out, show_frac=0.35):
    model = json.loads(Path(model_path).read_text())
    h = model["hidden_size"]
    w_in, w_rec, _, w_out, _, alpha = decode_genes(model["genes"], h)
    wmax = max(np.abs(w_in).max(), np.abs(w_rec).max(), np.abs(w_out).max())
    cut = show_frac * wmax

    W_IN, H_IN, XL, YL = 10.6, 3.6, (-1.4, 11.0), (-1.15, 5.7)
    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    ux, uy = W_IN / (XL[1] - XL[0]), H_IN / (YL[1] - YL[0])  # inches per data unit

    def node(x, y, r_in, **kw):  # round on paper although x/y scales differ
        ax.add_patch(Ellipse((x, y), 2 * r_in / ux, 2 * r_in / uy, **kw))

    xi, xh, xo = 0.0, 5.0, 9.0
    yi = np.linspace(4.6, -0.6, 11)
    yh = np.linspace(4.4, -0.4, h)
    yo = np.array([3.0, 1.0])

    def edge(x0, y0, x1, y1, w, rad=0.0):
        if abs(w) < cut:
            return
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-", lw=0.6 + 4.5 * abs(w) / wmax,
                                     color=POS if w > 0 else NEG, alpha=0.75, zorder=1))

    for j in range(h):
        for i in range(11):
            edge(xi + 0.16, yi[i], xh - 0.23, yh[j], w_in[j, i])
        for k in range(2):
            edge(xh + 0.23, yh[j], xo - 0.23, yo[k], w_out[k, j])
        for k in range(h):
            if k != j:
                edge(xh + 0.2, yh[k], xh + 0.2, yh[j], w_rec[j, k], rad=-0.6)
    for i, y in enumerate(yi):
        node(xi, y, 0.13, fc="#E9EDF3", ec=INK, lw=1.5, zorder=3)
        ax.text(xi - 0.45, y, IN_LABELS[i], ha="right", va="center", fontsize=17, color=INK)
    for j, y in enumerate(yh):
        node(xh, y, 0.19, fc="#FFE6C7", ec=INK, lw=1.8, zorder=3)
        ax.text(xh, y, f"h{j + 1}", ha="center", va="center", fontsize=16, zorder=4)
        ax.text(xh - 0.5, y, f"α={alpha[j]:.2f}", ha="right", va="center",
                fontsize=14, color=MUTED, zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
        # self-recurrence marker
        if abs(w_rec[j, j]) >= cut:
            ax.add_patch(FancyArrowPatch((xh + 0.25, y + 0.28), (xh + 0.25, y - 0.28),
                                         connectionstyle="arc3,rad=-2.2", arrowstyle="-",
                                         lw=0.6 + 4.5 * abs(w_rec[j, j]) / wmax,
                                         color=POS if w_rec[j, j] > 0 else NEG, zorder=2))
    for k, (y, lab) in enumerate(zip(yo, ["left wheel", "right wheel"])):
        node(xo, y, 0.19, fc="#D9F2E3", ec=INK, lw=1.8, zorder=3)
        ax.text(xo + 0.55, y, lab, ha="left", va="center", fontsize=17, color=INK)
    ax.text(xi, 5.25, "11 inputs", ha="center", fontsize=18, fontweight="bold", color=INK)
    ax.text(xh, 5.25, f"{h} leaky recurrent tanh units", ha="center", fontsize=18,
            fontweight="bold", color=INK)
    ax.text(xo, 5.25, "2 outputs (tanh)", ha="center", fontsize=18, fontweight="bold", color=INK)
    ax.plot([], [], color=POS, lw=4, label="positive weight")
    ax.plot([], [], color=NEG, lw=4, label="negative weight")
    ax.legend(loc="lower right", fontsize=15, frameon=False, bbox_to_anchor=(1.0, 0.04))
    ax.text(10.95, -1.05, f"edges with |w| ≥ {cut:.2f} shown ({int(show_frac*100)}% of max |w|);  α = evolved update rate",
            ha="right", fontsize=13, color=MUTED)
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- NR architecture
def _node(ax, x, y, w, h, text, fc, fs=17, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=fc, ec=INK, lw=1.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def _arrow(ax, p0, p1, rad=0.0, text=None, toff=(0, 0.18)):
    ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                 mutation_scale=22, lw=2.2, color=INK))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1], text,
                ha="center", va="bottom", fontsize=14, color=MUTED)


def nr_architecture(out):
    fig, ax = plt.subplots(figsize=(10.6, 3.6))
    sensor, lif, motor = "#E9EDF3", "#E8DDF5", "#D9F2E3"
    # top row: cue pathway
    _node(ax, 1.2, 3.2, 2.1, 1.0, "ground\ngs0-gs2", sensor)
    _node(ax, 3.9, 3.2, 2.5, 1.0, "cue encoder\n4·(0.5 − min gs)", "white", fs=15)
    _node(ax, 6.7, 3.2, 1.9, 1.0, "memory\nLIF cell M", lif, bold=True)
    _arrow(ax, (2.25, 3.2), (2.65, 3.2))
    _arrow(ax, (5.15, 3.2), (5.75, 3.2))
    ax.add_patch(FancyArrowPatch((6.25, 3.7), (7.15, 3.7), connectionstyle="arc3,rad=-1.6",
                                 arrowstyle="-|>", mutation_scale=22, lw=2.2, color=POS))
    ax.text(6.7, 4.75, "self-excitation: memory_gain · m", ha="center", fontsize=14, color=POS)
    # bottom row: steering pathway
    _node(ax, 1.2, 1.1, 2.1, 1.0, "proximity\nps0-ps7", sensor)
    _node(ax, 3.9, 1.1, 2.5, 1.2, "turn = (2m − 1)·front\n+ side", "white", fs=15)
    _node(ax, 6.7, 1.1, 1.9, 1.6, "motor\nLIF cells\nL+ L− R+ R−", lif, bold=True, fs=16)
    _node(ax, 9.25, 1.1, 2.0, 1.4, "spike-rate\ndecode →\nwheels", motor, fs=16)
    _arrow(ax, (2.25, 1.1), (2.65, 1.1))
    _arrow(ax, (5.15, 1.1), (5.75, 1.1))
    _arrow(ax, (7.65, 1.1), (8.25, 1.1))
    _arrow(ax, (6.2, 2.7), (4.6, 1.75), rad=0.15)
    ax.text(5.55, 2.35, "m = min(rate(M) / 100 Hz, 1)", ha="left", va="center", fontsize=14, color=MUTED)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0.15, 5.1)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ================================================================ re-plotted project data
# One style for every data figure in the technical figures: controller = colour, condition = line weight.
CTRL = {"BBR": "#1F77B4", "ER": "#C2570C", "NR": "#2E8B3A"}
BENCHMARK_RUN = "results/benchmark/final/20261205_140448_9d68ee"
ER_RUN = "results/er/seed2026_20261119_001534_30bfe9"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=16)
    ax.grid(alpha=0.25, lw=0.8)


def _trial(root, ctrl, maze, cond, rep):
    import gzip
    path = root / BENCHMARK_RUN / f"{ctrl}_{maze}_{cond}_{rep:02d}.json.gz"
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- BBR subsumption (from subsumption.py / epuck_bbr.py)
LAYERS = [  # name, trigger -> action, inhibited by
    ("L5 GoalStop", "dead end ahead → stop", ""),
    ("L4 AvoidObstacle", "front wall → pivot to open side", "L5"),
    ("L3 CueReflex", "black floor → cross to right wall", "L5, L4"),
    ("L2 WallFollow", "side wall near → follow nearer wall", "L5, L4, L3"),
    ("L0 Cruise", "always → forward, slight left drift", ""),
]


def bbr_subsumption(out):
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    ys = [4.6, 3.55, 2.5, 1.45, 0.4]
    lx, lw, lh = 2.75, 5.0, 0.82
    # sensor inputs: every layer except L0 reads proximity; L3 also reads the ground sensors
    top, bot = ys[0] + 0.38, ys[3] - 0.38
    ax.add_patch(FancyBboxPatch((0.0, bot), 2.05, top - bot, boxstyle="round,pad=0.03,rounding_size=0.1",
                                fc="#E9EDF3", ec=INK, lw=1.5))
    ax.text(1.03, (top + bot) / 2, "proximity IR\nps0\u2013ps7", ha="center", va="center", fontsize=17,
            color=INK, linespacing=1.15)
    for y in ys[:4]:
        ax.add_patch(FancyArrowPatch((2.1, y), (lx - 0.05, y), arrowstyle="-|>", mutation_scale=18,
                                     lw=1.6, color=MUTED))
    ax.add_patch(FancyBboxPatch((0.0, ys[4] - 0.36), 2.05, 0.72, boxstyle="round,pad=0.03,rounding_size=0.1",
                                fc="#E9EDF3", ec=INK, lw=1.5))
    ax.text(1.03, ys[4], "ground IR gs0\u2013gs2", ha="center", va="center", fontsize=15, color=INK)
    ax.plot([2.1, 2.42, 2.42], [ys[4], ys[4], ys[2] - 0.24], color=INK, lw=1.8)
    ax.add_patch(FancyArrowPatch((2.42, ys[2] - 0.24), (lx - 0.05, ys[2] - 0.24), arrowstyle="-|>",
                                 mutation_scale=18, lw=1.8, color=INK))
    for i, (name, rule, inhib) in enumerate(LAYERS):
        y = ys[i]
        ax.add_patch(FancyBboxPatch((lx, y - lh / 2), lw, lh, boxstyle="round,pad=0.03,rounding_size=0.1",
                                    fc="#E3EEF8", ec=CTRL["BBR"], lw=2))
        ax.text(lx + 0.15, y + 0.17, name, ha="left", va="center", fontsize=19, fontweight="bold", color=INK)
        ax.text(lx + 0.15, y - 0.2, rule, ha="left", va="center", fontsize=16, color=INK)
        if inhib:
            ax.text(lx + lw - 0.1, y + 0.17, f"inhibited by {inhib}", ha="right", va="center", fontsize=14,
                    color=POS, fontweight="bold")
        # output line to the suppression bus
        ax.plot([lx + lw, 8.55], [y, y], color=INK, lw=2)
        if i < len(LAYERS) - 1:
            ax.add_patch(Circle((8.7, y), 0.16, fc=REWARD, ec=INK, lw=1.5, zorder=3))
            ax.text(8.7, y, "S", ha="center", va="center", fontsize=14, fontweight="bold", zorder=4)
    ax.plot([8.7, 8.7], [ys[-1], ys[0]], color=INK, lw=2, zorder=2)
    ax.plot([8.55, 8.7], [ys[-1], ys[-1]], color=INK, lw=2)
    ax.add_patch(FancyArrowPatch((8.86, ys[0]), (9.25, ys[0]), arrowstyle="-|>", mutation_scale=20, lw=2, color=INK))
    ax.add_patch(FancyBboxPatch((9.3, ys[0] - 0.42), 1.25, 0.84, boxstyle="round,pad=0.03,rounding_size=0.1",
                                fc="#D9F2E3", ec=INK, lw=1.5))
    ax.text(9.92, ys[0], "wheels", ha="center", va="center", fontsize=16, color=INK)
    ax.text(9.8, 2.3, "S = suppression:\nhighest active,\nnon-inhibited\nlayer drives\nthe wheels",
            ha="center", va="center", fontsize=14, color=MUTED, linespacing=1.15)
    # Layer numbers are the `priority` values in subsumption.py; no layer has priority 1.
    ax.text(9.8, 0.55, "L0-L5 = priority\nin the code\n(no layer uses 1)",
            ha="center", va="center", fontsize=14, color=MUTED, linespacing=1.15)
    ax.set_xlim(-0.05, 10.6)
    ax.set_ylim(-0.1, 5.1)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- ER fitness progression (history.csv)
def er_fitness(root, out):
    import csv
    rows = list(csv.DictReader(open(root / ER_RUN / "history.csv")))
    g = np.array([int(r["generation"]) for r in rows])
    col = lambda k: np.array([float(r[k]) for r in rows])
    best, mean, std, worst = col("best"), col("mean"), col("std"), col("worst")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.fill_between(g, mean - std, mean + std, color=CTRL["ER"], alpha=0.15, lw=0, label="mean ± SD")
    ax.plot(g, best, color=CTRL["ER"], lw=3, label="best")
    ax.plot(g, mean, color=CTRL["ER"], lw=1.8, ls="--", label="mean")
    ax.plot(g, worst, color=MUTED, lw=1.2, ls=":", label="worst")
    ax.set_xlabel("generation (counted from 0)", fontsize=18)
    ax.set_ylabel("fitness", fontsize=18)
    ax.set_xlim(0, g.max())
    ax.set_ylim(-105, 175)
    _style(ax)
    ax.legend(fontsize=14, frameon=False, ncol=4, loc="upper left", handlelength=1.3, columnspacing=0.8,
              handletextpad=0.4, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- NR cue memory and the NR parameter study parameter study
# Recordings of the NR study (results/nr/frozen_study, baseline condition, seed 2026):
# Maze A and B with the hand-set parameters, and Maze B with one parameter changed.
NR_STUDY = "results/nr/frozen_study"
NR_VARIANTS = [  # recording, label, label position (s, Hz; None = at the line end), width, style, colour
    ("tau_0.01_baseline_B_00", "B, τm = 10 ms", None, 1.6, ":", "#1B5E20"),
    ("baseline_baseline_B_00", "B, θ = 1, τm = 20 ms", (10.3, 182), 2.6, "-", None),
    ("threshold_1.25_baseline_B_00", "B, θ = 1.25", None, 1.6, "-.", "#1B5E20"),
]


def _study_trial(root, name):
    import gzip
    with gzip.open(root / NR_STUDY / f"{name}.json.gz", "rt") as fh:
        return json.load(fh)


def nr_memory(root, out):
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.6, 3.5), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.5]})
    # Minimum ground reading and memory rate, Maze A vs Maze B (baseline parameters).
    for maze, ls in (("A", "--"), ("B", "-")):
        d = _study_trial(root, f"baseline_baseline_{maze}_00")
        tel = d["telemetry"]
        t = np.array([s["time_s"] for s in tel])
        gmin = np.array([min(s["sensors"][:3]) for s in tel])
        t_junc = next(p["time_s"] for p in d["trajectory"] if p["z"] <= ARM_Z[1])
        a0.plot(t, gmin, color=INK, lw=2, ls=ls)
        for ax in (a0, a1):
            ax.axvline(t_junc, color=MUTED, lw=1.2, ls=ls)
        if maze == "A":
            rate = np.array([s["neural"]["rate_hz"][0] for s in tel])
            a1.plot(t, rate, color=CTRL["NR"], lw=2.6, ls="--")
            a1.text(t[-1] + 0.3, 12, "A", fontsize=14, color=CTRL["NR"], va="bottom")
    # Memory rate in Maze B for the baseline and the two NR parameter study parameter changes.
    for name, label, where, lw, ls, colour in NR_VARIANTS:
        tel = _study_trial(root, name)["telemetry"]
        t = np.array([s["time_s"] for s in tel])
        rate = np.array([s["neural"]["rate_hz"][0] for s in tel])
        a1.plot(t, rate, color=colour or CTRL["NR"], lw=lw, ls=ls)
        x, y = where or (t[-1] + 0.3, rate[-1])
        a1.text(x, y, label, fontsize=14, color=colour or CTRL["NR"], va="center")
    # nr.py: m = min(rate(M) / 100 Hz, 1), so any rate above 100 Hz gives m = 1.
    a1.hlines(100, 0, 23.6, color=MUTED, lw=1, ls=(0, (1, 2)))  # stops before the end labels
    a1.text(10.3, 90, "100 Hz (m = 1)", fontsize=13, color=MUTED, va="top")
    a1.set_ylim(-15, 350)
    a1.text(t_junc + 0.2, 340, "junction", fontsize=15, color=MUTED, va="top")
    a0.set_ylabel("min ground", fontsize=16)
    a1.set_ylabel("memory rate (Hz)", fontsize=16)
    a1.set_xlabel("trial time (s)", fontsize=18)
    a1.set_xlim(0, 30)
    for ax in (a0, a1):
        _style(ax)
    from matplotlib.lines import Line2D
    a0.legend(handles=[Line2D([], [], color=INK, lw=2, ls="--", label="Maze A (no marker)"),
                       Line2D([], [], color=INK, lw=2, ls="-", label="Maze B (marker)")],
              fontsize=14, frameon=False, loc="lower right", ncol=1, handlelength=1.6,
              borderaxespad=0.1, labelspacing=0.2)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- trajectories, all controllers (benchmark)
def trajectories(root, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 4.1))
    for ax, maze in zip(axes, ("A", "B")):
        for w in WALLS:
            _box(ax, *w, color="#C9D2DE", lw=0)
        x0, x1 = REWARD_X[maze]
        ax.add_patch(Rectangle((x0, ARM_Z[0]), x1 - x0, ARM_Z[1] - ARM_Z[0], color=REWARD, alpha=0.45, lw=0))
        if maze == "B":
            _box(ax, *MARK, color="black", lw=0)
        for ctrl, colr in CTRL.items():
            for rep in range(10):
                d = _trial(root, ctrl, maze, "sensor_noise", rep)
                xs = [p["x"] for p in d["trajectory"]]
                zs = [p["z"] for p in d["trajectory"]]
                ax.plot(xs, zs, color=colr, lw=1.0, alpha=0.55)
            d = _trial(root, ctrl, maze, "baseline", 0)
            ax.plot([p["x"] for p in d["trajectory"]], [p["z"] for p in d["trajectory"]], color=colr, lw=3.2,
                    label=ctrl)
        ax.set_xlim(-0.45, 0.45)
        ax.set_ylim(0.455, -0.30)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"Maze {maze}", fontsize=19, color=INK, pad=2)
    axes[0].legend(fontsize=16, frameon=False, loc="lower left", bbox_to_anchor=(0.03, 0.03), handlelength=1.4)
    axes[1].text(0.27, 0.25, "thick: baseline\n(seed 2036)\n\nthin: 10 noisy\ntrials", ha="center",
                 va="center", fontsize=14, color=MUTED, linespacing=1.1)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.93, bottom=0.0, wspace=0.04)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    maze_schematic(out / "fig_maze_schematic.png")
    epuck_sensors(out / "fig_epuck_sensors.png")
    er_network(root / "results/er/seed2026_20261119_001534_30bfe9/best_model.json",
               out / "fig_er_network.png")
    nr_architecture(out / "fig_nr_architecture.png")
    bbr_subsumption(out / "fig_bbr_subsumption.png")
    er_fitness(root, out / "fig_er_fitness.png")
    nr_memory(root, out / "fig_nr_memory.png")
    trajectories(root, out / "fig_trajectories.png")
    print("wrote", *sorted(p.name for p in out.glob("fig_*.png")))


if __name__ == "__main__":
    main()
