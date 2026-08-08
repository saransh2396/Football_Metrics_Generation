"""Heatmaps for individual defensive-action types: recoveries, tackles, aerials, challenges."""

import os

from matplotlib.backends.backend_pdf import PdfPages
from mplsoccer import Pitch

DEFENSIVE_ACTION_TYPES = ["BallRecovery", "Clearance", "Tackle", "Interception", "Challenge", "Aerial"]


def split_defensive_actions(after_passing_sequence_df, team):
    """Split a team's defensive actions out by type (cell 91)."""
    team_df = after_passing_sequence_df[after_passing_sequence_df["team"] == team]
    team_df = team_df[team_df["type"].isin(DEFENSIVE_ACTION_TYPES)].reset_index(drop=True)

    return {
        "recovery": team_df[team_df["type"] == "BallRecovery"],
        "clearance": team_df[team_df["type"] == "Clearance"],
        "tackle": team_df[team_df["type"] == "Tackle"],
        "interception": team_df[team_df["type"] == "Interception"],
        "challenge": team_df[team_df["type"] == "Challenge"],
        "aerial": team_df[team_df["type"] == "Aerial"],
    }


def _heatmap(action_df, title, filename, output_dir):
    pitch = Pitch(pitch_type="opta", line_zorder=2, pitch_color="white", line_color="#c7d5cc")
    fig, ax = pitch.draw(figsize=(12, 10))
    bins = (6, 4)
    bs_heatmap = pitch.bin_statistic(action_df.x, action_df.y, statistic="count", bins=bins)
    pitch.heatmap(bs_heatmap, ax=ax, cmap="Blues")
    ax.set_title(title, fontsize=30, color="black")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    with PdfPages(out_path) as my_pdf:
        my_pdf.savefig(fig)
    return out_path


def plot_recovery_heatmap(action_dfs, team, comp, output_dir):
    """(cell 92)"""
    return _heatmap(action_dfs["recovery"], f"{team} ball recovery in {comp} - Poetic Scales",
                     f"{team} ball recovery Heat Map.pdf", output_dir)


def plot_tackle_heatmap(action_dfs, team, comp, output_dir):
    """(cell 93)"""
    return _heatmap(action_dfs["tackle"], f"{team} Tackle in {comp} - Poetic Scales",
                     f"{team} Tackle Heat Map.pdf", output_dir)


def plot_aerial_duels_heatmap(action_dfs, team, comp, output_dir):
    """(cell 94)"""
    return _heatmap(action_dfs["aerial"], f"{team} Aerial Duels in {comp} - Poetic Scales",
                     f"{team} Aerial Duels Heat Map.pdf", output_dir)


def plot_challenges_heatmap(action_dfs, team, comp, output_dir):
    """(cell 95)"""
    return _heatmap(action_dfs["challenge"], f"{team} Challenges in {comp} - Poetic Scales",
                     f"{team} Challenges Heat Map.pdf", output_dir)


def plot_all_defensive_action_heatmaps(after_passing_sequence_df, team, comp, output_dir):
    """Convenience wrapper that draws all four defensive-action heatmaps at once."""
    action_dfs = split_defensive_actions(after_passing_sequence_df, team)
    return [
        plot_recovery_heatmap(action_dfs, team, comp, output_dir),
        plot_tackle_heatmap(action_dfs, team, comp, output_dir),
        plot_aerial_duels_heatmap(action_dfs, team, comp, output_dir),
        plot_challenges_heatmap(action_dfs, team, comp, output_dir),
    ]
