"""Bar charts comparing every team across a set of metrics, with one team highlighted."""

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

from config import METRICS_FOR_COMPARISON

BACKGROUND = "black"
TEXT_COLOR = "white"
HIGHLIGHT_COLOR = "blue"
BAR_COLOR = "lightsteelblue"
TITLE_COLOR = "white"


def plot_metrics_comparison(teams_new_data_df, team, comp, output_dir, metrics=None):
    """Draw one sorted bar chart per metric (in METRICS_FOR_COMPARISON) and save them all to one PDF (cell 96)."""
    metrics = metrics or METRICS_FOR_COMPARISON

    mpl.rcParams["xtick.color"] = TEXT_COLOR
    mpl.rcParams["ytick.color"] = TEXT_COLOR
    mpl.rcParams["font.family"] = "Candara"
    mpl.rcParams["legend.fontsize"] = 15

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "Metrics_Comparisons.pdf")

    with PdfPages(out_path) as pdf:
        for metric in metrics:
            ascending_order = metric == "PPDA"
            sorted_df = teams_new_data_df.sort_values(by=metric, ascending=ascending_order).copy()
            sorted_df["bar_color"] = sorted_df["Team"].apply(lambda x: HIGHLIGHT_COLOR if x == team else BAR_COLOR)

            fig, ax = plt.subplots(figsize=(26, 10))
            fig.set_facecolor(BACKGROUND)
            ax.set_facecolor(BACKGROUND)

            sns.barplot(x="Team", y=metric, data=sorted_df, palette=sorted_df["bar_color"].tolist(), ax=ax)
            ax.set_title(f"{metric.replace('_', ' ')} in {comp} - Poetic Scales", fontsize=30, color=TITLE_COLOR)

            highlight_row = sorted_df[sorted_df["Team"] == team]
            if not highlight_row.empty:
                x_pos = sorted_df.index.get_loc(highlight_row.index[0])
                y_val = highlight_row[metric].values[0]
                ax.text(x_pos, y_val + 0.5, team, ha="center", color=HIGHLIGHT_COLOR, fontsize=16, weight="bold")

            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    return out_path
