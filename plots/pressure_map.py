"""Per-team pressure (tackle/interception/challenge/foul) distribution map."""

import os

import matplotlib.patheffects as path_effects
import mplsoccer
from matplotlib.backends.backend_pdf import PdfPages

PRESSURE_EVENT_TYPES = ["Tackle", "Interception", "Challenge", "Foul"]
PITCH_POSITIONS = ["horizontal", "vertical", "full"]


def plot_pressure_map(after_passing_sequence_df, team, comp, output_dir):
    """Draw horizontal/vertical/full pressure heatmaps for `team` (cell 88)."""
    team_df = after_passing_sequence_df[after_passing_sequence_df["team"] == team].reset_index(drop=True)
    team_pressure = team_df[team_df["type"].isin(PRESSURE_EVENT_TYPES)].reset_index(drop=True)

    path_eff = [path_effects.Stroke(linewidth=3, foreground="Blue"), path_effects.Normal()]

    pitch = mplsoccer.VerticalPitch(pitch_color="white", line_zorder=2, line_color="black")
    fig, axs = pitch.grid(nrows=1, ncols=3, title_height=0.08, axis=False)

    for idx, ax in enumerate(axs["pitch"]):
        pos = PITCH_POSITIONS[idx]
        bin_statistic = pitch.bin_statistic_positional(
            team_pressure["x"], team_pressure["y"], statistic="count", positional=pos, normalize=True
        )
        pitch.heatmap_positional(bin_statistic, ax=ax, cmap="rocket_r", edgecolors="black")
        pitch.scatter(team_pressure["x"], team_pressure["y"], c="black", s=2, ax=ax, alpha=0.5)
        pitch.label_heatmap(bin_statistic, color="white", fontsize=20, ax=ax, ha="center", va="center",
                             str_format="{:.0%}", path_effects=path_eff)

        axs["title"].text(0.5, 0.5, f"{team} Pressure map in {comp} - Poetic Scales ", color="yellow",
                           va="center", ha="center", path_effects=path_eff, fontsize=25)
        ax.set_title(pos.capitalize())

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team}_Pressure.pdf")
    with PdfPages(out_path) as my_pdf:
        my_pdf.savefig(fig)

    return out_path
