"""High-turnover heatmap and corner-kick end-location map."""

import os

from matplotlib.backends.backend_pdf import PdfPages
from mplsoccer import VerticalPitch, Pitch


def plot_high_turnovers_map(after_passing_sequence_df, team, comp, output_dir):
    """Heatmap of high turnovers won by `team` (cell 89)."""
    df_turnover_team = after_passing_sequence_df[after_passing_sequence_df["team"] == team].reset_index(drop=True)
    df_turnover_team = df_turnover_team[df_turnover_team["high_turnovers"] == True].reset_index(drop=True)

    pitch = VerticalPitch(pitch_type="opta", line_zorder=2, pitch_color="white", line_color="black",
                           goal_type="box", corner_arcs=True, half=True)
    bins = (6, 5)
    fig, ax = pitch.draw(figsize=(16, 11), constrained_layout=False, tight_layout=True)

    bs_heatmap = pitch.bin_statistic(df_turnover_team.x, df_turnover_team.y, statistic="count", bins=bins)
    pitch.heatmap(bs_heatmap, ax=ax, cmap="Blues")
    ax.set_title(f"{team} High Turnovers in {comp}", fontsize=30, color="black")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team}_High_Turnover.pdf")
    with PdfPages(out_path) as my_pdf:
        my_pdf.savefig(fig)

    return out_path


def plot_corner_end_locations(after_passing_sequence_df, team, output_dir):
    """Hexbin of where a team's corner-kick sequences end up (cell 90)."""
    pitch = VerticalPitch(pitch_type="opta", line_zorder=1, pitch_color="white", line_color="black", half=True)
    fig, ax = pitch.draw(figsize=(16, 11), constrained_layout=True, tight_layout=True)
    fig.set_facecolor("#22312b")

    team_df = after_passing_sequence_df[after_passing_sequence_df["team"] == team].reset_index(drop=True)
    team_df = team_df[(team_df["x"] > 99)].reset_index(drop=True)

    pitch.hexbin(team_df.endX, team_df.endY, ax=ax, edgecolors="Blue", gridsize=(8, 8), cmap="Blues")
    ax.set_title(f"{team} corner end locations", fontsize=35, weight="heavy", color="white")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team} corner end locations.pdf")
    with PdfPages(out_path) as my_pdf:
        my_pdf.savefig(fig)

    return out_path
