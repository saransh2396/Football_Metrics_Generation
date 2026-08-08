"""Per-team pass heatmap."""

import os

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mplsoccer import Pitch


def plot_pass_heatmap(final_df_pass, team, output_dir):
    """Draw a count-based pass heatmap for `team` and save as a PDF (cell 85)."""
    df_pass_team = final_df_pass[final_df_pass["team"] == team].reset_index(drop=True)

    pitch = Pitch(pitch_type="opta", line_zorder=2, pitch_color="#27B1A4", line_color="black")
    bins = (6, 4)
    font = {"family": "serif", "color": "black", "weight": "bold", "size": 30}

    fig, ax = pitch.draw(figsize=(16, 11), constrained_layout=True, tight_layout=True)
    bs_heatmap = pitch.bin_statistic(df_pass_team.x, df_pass_team.y, statistic="count", bins=bins)
    pitch.heatmap(bs_heatmap, ax=ax, cmap="Blues")

    plt.title(f"{team} pass flow map - Poetic Scales", fontdict=font)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team} Passing Heat Map.pdf")
    with PdfPages(out_path) as my_pdf:
        my_pdf.savefig(fig)

    return out_path
