"""Shot-location maps: shots taken by a team, and shots conceded by it."""

import os

from matplotlib.backends.backend_pdf import PdfPages
from mplsoccer import VerticalPitch


def _draw_shots(ax, pitch, shots_df):
    for _, row in shots_df.iterrows():
        if row["type"] == "Goal":
            pitch.scatter(row.x, row.y, alpha=1, s=500, color="blue", ax=ax, edgecolors="black")
        else:
            pitch.scatter(row.x, row.y, alpha=0.2, s=500, color="blue", ax=ax, edgecolors="black")


def plot_shots_map(after_passing_sequence_df, team, comp, output_dir):
    """Plot every shot taken by `team` (cell 86). Expects rows already filtered to Goal_Mouth_Y > 0."""
    shots_df = after_passing_sequence_df[after_passing_sequence_df["Goal_Mouth_Y"] > 0].reset_index(drop=True)
    shots_df_team = shots_df[shots_df["team"] == team].reset_index(drop=True)

    pitch = VerticalPitch(pitch_type="opta", pitch_color="white", line_color="black", half=True, goal_type="box")
    fig, ax = pitch.draw(figsize=(16, 10))
    ax_team2 = fig.add_axes([0.5, 0.05, 0.4, 0.5])
    ax_team2.axis("off")

    _draw_shots(ax, pitch, shots_df_team)
    ax.set_title(f"{team} shots in {comp}", fontsize=30)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team}_Shots_map.pdf")
    with PdfPages(out_path) as my_pdf:
        my_pdf.savefig(fig)

    return out_path


def plot_shots_against_map(after_passing_sequence_df, team, comp, output_dir):
    """Plot every shot conceded by `team` across its matches (cell 87)."""
    team_required_games = [g for g in after_passing_sequence_df["game"].unique() if team in g]
    req_team_data_df = after_passing_sequence_df[after_passing_sequence_df["game"].isin(team_required_games)].reset_index(drop=True)

    req_team_shots_df = req_team_data_df[req_team_data_df["Goal_Mouth_Y"] > 0].reset_index(drop=True)
    req_team_shots_df = req_team_shots_df[req_team_shots_df["team"] != team].reset_index(drop=True)

    pitch = VerticalPitch(pitch_type="opta", pitch_color="white", line_color="black", half=True, goal_type="box")
    fig, ax = pitch.draw(figsize=(16, 10))
    ax_team2 = fig.add_axes([0.5, 0.05, 0.4, 0.5])
    ax_team2.axis("off")

    _draw_shots(ax, pitch, req_team_shots_df)
    ax.set_title(f"Shots Conceded by {team} in {comp}", fontsize=30, color="black")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"Against_{team}_Shots_map.pdf")
    with PdfPages(out_path) as my_pdf:
        my_pdf.savefig(fig)

    return out_path
