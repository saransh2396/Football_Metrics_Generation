"""Per-team xT-by-zone heatmap."""

import os

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mplsoccer import Pitch

from config import WATERMARK_TEXT


def plot_xt_zone(final_df_pass, team, comp, output_dir):
    """Draw the xT-by-zone heatmap for `team` and save as a PDF (cell 82)."""
    df_pass_team = final_df_pass[final_df_pass["team"] == team].reset_index(drop=True)
    df_pass_team = df_pass_team[df_pass_team["x"] < 99].reset_index(drop=True)

    pitch = Pitch(pitch_type="opta", line_zorder=2, pitch_color="#101010", line_color="black")
    bins = (6, 5)
    fig, ax = pitch.draw(figsize=(16, 11), constrained_layout=True, tight_layout=True)

    bin_statistic = pitch.bin_statistic(
        df_pass_team.x, df_pass_team.y, values=df_pass_team["xT"], statistic="sum", bins=bins, normalize=True
    )
    pitch.heatmap(bin_statistic, ax=ax, cmap="Blues", edgecolor="black")

    ax.set_title(f"{team} xT_zone in {comp}  - Poetic Scales", fontsize=30, color="black")
    plt.text(x=-2, y=-3, s=WATERMARK_TEXT, size=12, color="black",
              bbox=dict(boxstyle="round", ec="red", fc="#d9f783"))

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team}_xT_zone_graph.pdf")
    with PdfPages(out_path) as my_pdf:
        my_pdf.savefig(fig)

    return out_path
