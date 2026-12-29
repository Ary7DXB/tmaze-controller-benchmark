"""BBR figures: subsumption-architecture diagram and trajectory plot.

Usage (from the project root):
    python3 tools/reporting/generate_bbr_diagram.py

Draws the five-layer subsumption diagram, and the Maze A / Maze B trajectories
coloured by the active layer from results/bbr/original/bbr_results.json.
Writes both as 300 dpi PNGs to results/bbr/regenerated_figures/.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle
import json
import os
import shutil

# Set crisp publication font settings
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#334155'
plt.rcParams['axes.linewidth'] = 1.2


def draw_subsumption_diagram(save_path):
    """
    Generate a high-resolution (300 DPI) Brooks-style Subsumption Architecture
    diagram clearly illustrating:
      - e-puck Sensory Inputs (Left)
      - 5 Priority-Ordered Behavioural Layers (Stacked Bottom-to-Top: L0 -> L5)
      - Explicit Inhibition (I) and Suppression (S) nodes on vertical bus lines
      - Wheel Motor Actuators (Right)
    """
    fig, ax = plt.subplots(figsize=(16, 10), dpi=300)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10.5)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    # Title Banner
    ax.text(
        8.0, 10.05,
        "BBR: e-puck Subsumption Architecture (Behaviour-Based Robotics)",
        ha='center', va='center', fontsize=20, fontweight='bold', color='#0f172a'
    )
    ax.text(
        8.0, 9.60,
        "Stateless Reactive Hierarchy with Cross-Layer Inhibition (I), Output Suppression (S), and Embodied Wall-Side Memory",
        ha='center', va='center', fontsize=12.5, style='italic', color='#475569'
    )

    # Column Headers
    headers = [
        (2.1, 9.05, "SENSORY INPUTS\n(e-puck Robot)", "#1e3a8a", "#dbeafe"),
        (8.0, 9.05, "LAYERED SUBSUMPTION BEHAVIOURS\n(Ordered by Priority: Top = Highest, Bottom = Lowest)", "#065f46", "#d1fae5"),
        (14.1, 9.05, "ACTUATOR OUTPUTS\n(Differential Drive)", "#7c2d12", "#ffedd5"),
    ]
    for x, y, text, fg, bg in headers:
        w = 3.4 if x != 8.0 else 6.8
        box = FancyBboxPatch(
            (x - w / 2, y - 0.38), w, 0.76,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=bg, edgecolor=fg, linewidth=1.8
        )
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=11.5, fontweight='bold', color=fg)

    # 1. Sensor Boxes (Left Column)
    sensors = [
        ("s_front", 2.1, 7.2, "Front Proximity Sensors\nps0, ps7, ps1, ps6\n(Range: [0, 4095] -> [0, 1])", "#1d4ed8", "#eff6ff"),
        ("s_ground", 2.1, 4.9, "Ground IR Sensors\ngs0, gs1, gs2\n(Black Marker < 0.50)", "#4338ca", "#eef2ff"),
        ("s_side", 2.1, 2.6, "Lateral Proximity Sensors\nLeft: ps5, ps6 | Right: ps2, ps1\n(Corridor Wall Tracking)", "#0369a1", "#f0f9ff"),
    ]
    for sid, x, y, label, edge, face in sensors:
        b = FancyBboxPatch(
            (x - 1.65, y - 0.65), 3.3, 1.3,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=face, edgecolor=edge, linewidth=2.0
        )
        ax.add_patch(b)
        lines = label.split("\n")
        ax.text(x, y + 0.32, lines[0], ha='center', va='center', fontsize=11.5, fontweight='bold', color=edge)
        ax.text(x, y - 0.05, lines[1], ha='center', va='center', fontsize=10.5, fontweight='bold', color='#1e293b')
        ax.text(x, y - 0.36, lines[2], ha='center', va='center', fontsize=9.5, color='#475569')

    # 2. Subsumption Layers (Center Column, Top=L5 to Bottom=L0)
    layers = [
        (
            "L5", 7.6, 7.85,
            "Layer 5 (Priority 5 - Highest): GoalStopBehavior",
            "Precondition: Enclosed on 3 sides at end of reward arm (ps0,ps7 > 0.12 & ps5,ps2 > 0.08)\nAction: Halt wheels (v_L = 0.0, v_R = 0.0)",
            "#991b1b", "#fef2f2"
        ),
        (
            "L4", 7.6, 6.20,
            "Layer 4 (Priority 4): EmergencyAvoidBehavior",
            "Precondition: Front wall close (max(ps0, ps7, 0.7*ps1, 0.7*ps6) > 0.10)\nAction: Pivot toward open arm away from higher side proximity pressure",
            "#c2410c", "#fff7ed"
        ),
        (
            "L3", 7.6, 4.55,
            "Layer 3 (Priority 3): CueReflexBehavior (Lateral Wall Shift)",
            "Precondition: Ground sensors over black marker (min(gs0, gs1, gs2) < 0.50)\nAction: Shift robot across corridor to right wall (X = +0.022m) & align parallel",
            "#6d28d9", "#f5f3ff"
        ),
        (
            "L2", 7.6, 2.90,
            "Layer 2 (Priority 2): WallFollowBehavior (Embodied Spatial State)",
            "Precondition: Near left or right corridor wall (max(ps5, ps2, ps6, ps1) > 0.065)\nAction: Proportional wall-hugging (target=0.13) & corner turning into open T-arm",
            "#047857", "#ecfdf5"
        ),
        (
            "L0", 7.6, 1.25,
            "Layer 0 (Priority 0 - Lowest): DefaultCruiseBehavior",
            "Precondition: Always active (base exploratory drive)\nAction: Forward drive with gentle left drift (v_L = 0.72, v_R = 0.80) toward left wall",
            "#334155", "#f8fafc"
        ),
    ]

    for lid, x, y, title, desc, edge, face in layers:
        b = FancyBboxPatch(
            (x - 3.1, y - 0.58), 6.2, 1.16,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=face, edgecolor=edge, linewidth=2.2
        )
        ax.add_patch(b)
        ax.text(x - 2.95, y + 0.28, title, ha='left', va='center', fontsize=11.5, fontweight='bold', color=edge)
        dlines = desc.split("\n")
        ax.text(x - 2.95, y - 0.06, dlines[0], ha='left', va='center', fontsize=9.6, color='#1e293b')
        ax.text(x - 2.95, y - 0.34, dlines[1], ha='left', va='center', fontsize=9.6, fontweight='bold', color='#334155')

    # 3. Sensor-to-Layer Arrows (Left -> Center)
    arrow_kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.8)
    # Front proximity -> L5, L4
    ax.annotate("", xy=(4.5, 8.0), xytext=(3.75, 7.45), arrowprops=dict(**arrow_kw, color="#1d4ed8"))
    ax.annotate("", xy=(4.5, 6.35), xytext=(3.75, 7.05), arrowprops=dict(**arrow_kw, color="#1d4ed8"))

    # Ground sensors -> L3
    ax.annotate("", xy=(4.5, 4.55), xytext=(3.75, 4.90), arrowprops=dict(**arrow_kw, color="#4338ca"))

    # Side proximity -> L5, L4, L3, L2
    ax.annotate("", xy=(4.5, 7.65), xytext=(3.75, 2.95), arrowprops=dict(**arrow_kw, color="#0369a1", connectionstyle="arc3,rad=-0.12"))
    ax.annotate("", xy=(4.5, 6.00), xytext=(3.75, 2.80), arrowprops=dict(**arrow_kw, color="#0369a1", connectionstyle="arc3,rad=-0.08"))
    ax.annotate("", xy=(4.5, 4.35), xytext=(3.75, 2.65), arrowprops=dict(**arrow_kw, color="#0369a1", connectionstyle="arc3,rad=-0.05"))
    ax.annotate("", xy=(4.5, 2.90), xytext=(3.75, 2.50), arrowprops=dict(**arrow_kw, color="#0369a1"))

    # 4. Internal Inhibition (I) Connections between layers (Left side of center boxes)
    # Show inhibition lines descending from L5->L4, L4->L3, L3->L2
    inh_pairs = [
        (7.85, 6.20, "Inhibits"),
        (6.20, 4.55, "Inhibits"),
        (4.55, 2.90, "Inhibits"),
    ]
    for y_top, y_bot, lbl in inh_pairs:
        y_mid = (y_top + y_bot) / 2.0
        ax.annotate(
            "", xy=(6.8, y_bot + 0.58), xytext=(6.8, y_top - 0.58),
            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", lw=1.8, ls="--", color="#dc2626")
        )
        c = Circle((6.8, y_mid), 0.16, facecolor="#fee2e2", edgecolor="#dc2626", lw=1.8, zorder=5)
        ax.add_patch(c)
        ax.text(6.8, y_mid, "I", ha='center', va='center', fontsize=9.5, fontweight='bold', color="#991b1b", zorder=6)
        ax.text(7.05, y_mid, "Inhibits when active", ha='left', va='center', fontsize=8.8, style='italic', color="#991b1b")

    # 5. Output Suppression Bus (Right side of layers -> Actuators)
    bus_x = 11.75
    # Vertical arbitration bus from L0 (y=1.25) up to L5 (y=7.85)
    ax.plot([bus_x, bus_x], [1.25, 7.85], color="#0f172a", lw=2.6, zorder=2)

    layer_ys = [
        (7.85, "#991b1b", True),
        (6.20, "#c2410c", True),
        (4.55, "#6d28d9", True),
        (2.90, "#047857", True),
        (1.25, "#334155", False),
    ]
    for y, col, has_s in layer_ys:
        # Horizontal line from layer box (x=10.7) to bus_x (11.75)
        ax.annotate(
            "", xy=(bus_x - 0.22 if has_s else bus_x, y), xytext=(10.7, y),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", lw=2.2, color=col)
        )
        if has_s:
            sc = Circle((bus_x, y), 0.22, facecolor="#fef3c7", edgecolor="#d97706", lw=2.0, zorder=6)
            ax.add_patch(sc)
            ax.text(bus_x, y, "S", ha='center', va='center', fontsize=10.5, fontweight='bold', color="#92400e", zorder=7)

    # Final arbitrated command arrow from bus to Actuator Box
    act_x, act_y = 14.3, 4.55
    ax.annotate(
        "", xy=(act_x - 1.50, act_y), xytext=(bus_x + 0.22, act_y),
        arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.38", lw=2.8, color="#0f172a")
    )
    ax.text(
        (bus_x + 0.22 + act_x - 1.50) / 2, act_y + 0.42,
        "Arbitrated\nCommand", ha='center', va='center', fontsize=9.2, fontweight='bold', color="#0f172a"
    )

    # Actuator Box
    act_box = FancyBboxPatch(
        (act_x - 1.50, act_y - 1.15), 3.0, 2.3,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#fff7ed", edgecolor="#c2410c", linewidth=2.2
    )
    ax.add_patch(act_box)
    ax.text(act_x, act_y + 0.65, "e-puck Wheel Motors", ha='center', va='center', fontsize=12, fontweight='bold', color="#9a3412")
    ax.text(act_x, act_y + 0.15, "Left Motor: v_left\nRight Motor: v_right", ha='center', va='center', fontsize=10.5, fontweight='bold', color="#1e293b")
    ax.text(act_x, act_y - 0.55, "Bounded to [-3.0, +3.0] rad/s\nDirectly modifies robot pose\nin T-Maze environment", ha='center', va='center', fontsize=9.2, color="#475569")

    # Legend Box at bottom right
    leg_box = FancyBboxPatch(
        (12.2, 0.70), 3.5, 1.85,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.5
    )
    ax.add_patch(leg_box)
    ax.text(13.95, 2.28, "Subsumption Notation", ha='center', va='center', fontsize=10.5, fontweight='bold', color="#0f172a")

    c_i = Circle((12.55, 1.78), 0.15, facecolor="#fee2e2", edgecolor="#dc2626", lw=1.6)
    ax.add_patch(c_i)
    ax.text(12.55, 1.78, "I", ha='center', va='center', fontsize=9, fontweight='bold', color="#991b1b")
    ax.text(12.82, 1.78, "Inhibition: Disables lower\nlayer activation", ha='left', va='center', fontsize=8.8, color="#334155")

    c_s = Circle((12.55, 1.12), 0.15, facecolor="#fef3c7", edgecolor="#d97706", lw=1.6)
    ax.add_patch(c_s)
    ax.text(12.55, 1.12, "S", ha='center', va='center', fontsize=9, fontweight='bold', color="#92400e")
    ax.text(12.82, 1.12, "Suppression: Overrides lower\nlayer motor outputs", ha='left', va='center', fontsize=8.8, color="#334155")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved high-res Subsumption Architecture diagram to: {save_path}")


def draw_bbr_trajectories(results_json_path, save_path):
    """
    Generate a high-resolution (300 DPI) side-by-side trajectory & behavior layer
    plot from the verified Webots BBR telemetry (`bbr_results.json`).
    """
    with open(results_json_path, "r") as f:
        data = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), dpi=300)
    fig.patch.set_facecolor('white')

    layer_colors = {
        "L0_Cruise": "#64748b",
        "L2_WallFollow": "#059669",
        "L3_CueReflex": "#7c3aed",
        "L4_AvoidObstacle": "#ea580c",
        "L5_GoalStop": "#dc2626",
    }

    configs = [
        ("Maze_A", "T-Maze A (No Floor Marker -> Turn LEFT)", False, axes[0]),
        ("Maze_B", "T-Maze B (Black Floor Marker -> Turn RIGHT)", True, axes[1]),
    ]

    for key, title, has_marker, ax in configs:
        res = data[key]
        traj = res["trajectory"]
        layers = res["active_layers"]

        ax.set_title(title, fontsize=13.5, fontweight='bold', color='#0f172a', pad=10)
        ax.set_facecolor('#f8fafc')

        # Draw T-Maze Walls (matching Webots world coordinates)
        wall_color = '#fca5a5'
        wall_edge = '#dc2626'
        # Top wall (Z = -0.212 to -0.272)
        ax.add_patch(mpatches.Rectangle((-0.42, -0.272), 0.84, 0.06, facecolor=wall_color, edgecolor=wall_edge, lw=1.5))
        # Left stem wall (X = -0.095 to -0.045, Z = -0.077 to 0.423)
        ax.add_patch(mpatches.Rectangle((-0.095, -0.077), 0.05, 0.50, facecolor=wall_color, edgecolor=wall_edge, lw=1.5))
        # Right stem wall (X = +0.062 to +0.112, Z = -0.069 to 0.423)
        ax.add_patch(mpatches.Rectangle((0.062, -0.069), 0.05, 0.492, facecolor=wall_color, edgecolor=wall_edge, lw=1.5))
        # Horizontal left arm bottom wall
        ax.add_patch(mpatches.Rectangle((-0.42, -0.107), 0.35, 0.05, facecolor=wall_color, edgecolor=wall_edge, lw=1.5))
        # Horizontal right arm bottom wall
        ax.add_patch(mpatches.Rectangle((0.062, -0.107), 0.358, 0.05, facecolor=wall_color, edgecolor=wall_edge, lw=1.5))

        # Reward Zones
        ax.add_patch(mpatches.Rectangle((-0.41, -0.212), 0.13, 0.105, facecolor='#bbf7d0' if not has_marker else '#f1f5f9', edgecolor='#16a34a' if not has_marker else '#94a3b8', ls='--', lw=1.5))
        ax.text(-0.345, -0.16, "LEFT\nREWARD" if not has_marker else "Left Arm", ha='center', va='center', fontsize=9, fontweight='bold', color='#15803d' if not has_marker else '#64748b')

        ax.add_patch(mpatches.Rectangle((0.28, -0.212), 0.13, 0.105, facecolor='#bbf7d0' if has_marker else '#f1f5f9', edgecolor='#16a34a' if has_marker else '#94a3b8', ls='--', lw=1.5))
        ax.text(0.345, -0.16, "RIGHT\nREWARD" if has_marker else "Right Arm", ha='center', va='center', fontsize=9, fontweight='bold', color='#15803d' if has_marker else '#64748b')

        # Black Marker in Maze B
        if has_marker:
            ax.add_patch(mpatches.Rectangle((-0.045, 0.153), 0.107, 0.08, facecolor='#1e293b', edgecolor='black', alpha=0.85, zorder=2))
            ax.text(0.008, 0.193, "Black Cue\nMarker", ha='center', va='center', fontsize=8.5, fontweight='bold', color='white', zorder=3)

        # Plot Trajectory colored by Active Subsumption Layer
        for i in range(len(traj) - 1):
            x0, z0 = traj[i]
            x1, z1 = traj[i + 1]
            lname = layers[i]
            col = layer_colors.get(lname, "#0284c7")
            ax.plot([x0, x1], [z0, z1], color=col, lw=2.8, zorder=4)

        # Start and End Markers
        ax.scatter([traj[0][0]], [traj[0][1]], color='#2563eb', s=90, zorder=6, label='Start Pose (0.007, 0.35)')
        ax.scatter([traj[-1][0]], [traj[-1][1]], color='#dc2626', marker='*', s=160, zorder=6, label=f'Goal Reached ({res["goal_time_s"]}s)')

        # Invert Y axis so Z=+0.40 is at bottom and T-junction (Z=-0.20) is at top (matching Figure 1!)
        ax.set_xlim(-0.44, 0.44)
        ax.set_ylim(0.42, -0.30)
        ax.set_xlabel("World X Coordinate (m)  [Left < 0 | Right > 0]", fontsize=11, fontweight='bold')
        ax.set_ylabel("World Z Coordinate (m)  [Corridor Entrance -> Junction]", fontsize=11, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.5)

    # Custom Legend for Subsumption Layers
    legend_handles = [
        mpatches.Patch(color="#059669", label="L2: WallFollowBehavior (Embodied Wall Hugging)"),
        mpatches.Patch(color="#7c3aed", label="L3: CueReflexBehavior (Marker Lateral Shift)"),
        mpatches.Patch(color="#ea580c", label="L4: EmergencyAvoidBehavior (Junction Turn)"),
        mpatches.Patch(color="#64748b", label="L0: DefaultCruiseBehavior (Base Drift)"),
    ]
    fig.legend(handles=legend_handles, loc='lower center', ncol=2, fontsize=10.5, frameon=True, bbox_to_anchor=(0.5, -0.07))

    plt.suptitle("Verified Webots R2023b BBR Trajectories & Active Subsumption Layers", fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved high-res BBR Trajectory plot to: {save_path}")


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results", "bbr", "regenerated_figures"))
    os.makedirs(base_dir, exist_ok=True)
    diag_path = os.path.join(base_dir, "bbr_subsumption_architecture_300dpi.png")
    traj_path = os.path.join(base_dir, "bbr_trajectories_300dpi.png")
    results_json = os.path.join(base_dir, "..", "original", "bbr_results.json")

    draw_subsumption_diagram(diag_path)
    if os.path.exists(results_json):
        draw_bbr_trajectories(results_json, traj_path)

    # Optional: copy to environment artifact directory if specified in environment
    artifact_dir = os.environ.get("ARTIFACT_DIR")
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy(diag_path, os.path.join(artifact_dir, "bbr_subsumption_architecture_300dpi.png"))
        if os.path.exists(traj_path):
            shutil.copy(traj_path, os.path.join(artifact_dir, "bbr_trajectories_300dpi.png"))
