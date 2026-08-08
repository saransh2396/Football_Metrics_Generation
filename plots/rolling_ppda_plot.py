"""
Rolling PPDA — Visualisations
==============================
Two plots:

1. Single-team line chart
   Shows PPDA_window across all 15-minute slots, aggregated (mean ± std)
   over all games the team played.  A horizontal dashed line marks the
   match-level average.  Lower = more intense pressing.

2. Multi-team heatmap
   Teams on the y-axis, time windows on the x-axis, cell colour = PPDA.
   Instantly reveals which teams press hardest in which phase of the game.
   One clear view — coaches love it.
"""

import os

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

BACKGROUND  = "#1C1C1C"
TEXT_COLOUR = "#F0F0F0"
GRID_COLOUR = "#3A3A3A"
ACCENT      = "#FBC806"
LINE_COLOUR = "#4FC3F7"   # sky blue for the rolling line


# ──────────────────────────────────────────────────────────────────────────────
# 1. Single-team PPDA line across windows
# ──────────────────────────────────────────────────────────────────────────────

def plot_team_rolling_ppda(window_ppda_df: pd.DataFrame, team: str,
                            comp: str, output_dir: str) -> str:
    """
    Line chart of average PPDA_window per time slot for `team`.
    Shaded band = ± 1 std across games.
    """
    team_df = window_ppda_df[window_ppda_df["team"] == team].copy()

    agg = (
        team_df.groupby(["window_start_min", "window_label"])
        .agg(mean_ppda=("PPDA_window", "mean"),
             std_ppda =("PPDA_window", "std"),
             n        =("PPDA_window", "count"))
        .reset_index()
        .sort_values("window_start_min")
    )
    agg["std_ppda"] = agg["std_ppda"].fillna(0)

    overall_mean = team_df["PPDA_window"].mean()

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    x_vals = np.arange(len(agg))
    ax.plot(x_vals, agg["mean_ppda"], color=LINE_COLOUR, lw=2.5,
            marker="o", ms=7, zorder=3, label="Avg PPDA per window")
    ax.fill_between(x_vals,
                     agg["mean_ppda"] - agg["std_ppda"],
                     agg["mean_ppda"] + agg["std_ppda"],
                     color=LINE_COLOUR, alpha=0.18, zorder=2, label="±1 std")

    ax.axhline(overall_mean, color=ACCENT, lw=1.5, ls="--",
               label=f"Season avg PPDA = {overall_mean:.2f}")

    # Annotate values on dots
    for i, row in agg.iterrows():
        if not np.isnan(row["mean_ppda"]):
            ax.text(x_vals[i], row["mean_ppda"] + 0.15,
                    f"{row['mean_ppda']:.1f}", ha="center",
                    color=TEXT_COLOUR, fontsize=8)

    ax.set_xticks(x_vals)
    ax.set_xticklabels(agg["window_label"], color=TEXT_COLOUR, fontsize=10)
    ax.set_ylabel("PPDA  (lower = more intense pressing)", color=TEXT_COLOUR, fontsize=12)
    ax.set_title(f"{team} — PPDA across 15-min windows  |  {comp}",
                 color=ACCENT, fontsize=15, weight="bold", pad=14)

    # Invert y so "better pressing" (lower PPDA) reads as higher on the chart
    ax.invert_yaxis()
    ax.tick_params(colors=TEXT_COLOUR)
    ax.grid(color=GRID_COLOUR, linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOUR)

    ax.legend(fontsize=9, facecolor="#2A2A2A", edgecolor=GRID_COLOUR,
               labelcolor=TEXT_COLOUR)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team}_rolling_ppda.pdf")
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# 2. All-teams PPDA heatmap
# ──────────────────────────────────────────────────────────────────────────────

def plot_rolling_ppda_heatmap(team_avg_window_ppda_df: pd.DataFrame,
                               comp: str, highlight_team: str,
                               output_dir: str) -> str:
    """
    Heatmap: teams (rows) × time windows (cols), coloured by avg PPDA.
    Green = low PPDA (high press); red = high PPDA (passive).
    """
    df = team_avg_window_ppda_df.copy().rename(columns={"Team": "team"}) \
        if "Team" in team_avg_window_ppda_df.columns else team_avg_window_ppda_df.copy()

    pivot = (
        df.pivot(index="team", columns="window_label", values="avg_PPDA_window")
    )

    # Sort windows by start minute
    window_order = (
        df[["window_label", "window_start_min"]]
        .drop_duplicates()
        .sort_values("window_start_min")["window_label"]
        .tolist()
    )
    pivot = pivot.reindex(columns=window_order)
    pivot = pivot.sort_values(pivot.columns[0])

    fig, ax = plt.subplots(figsize=(len(window_order) * 1.4 + 2, len(pivot) * 0.7 + 2))
    fig.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    # Green = low PPDA (pressing), Red = high PPDA (passive)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "ppda_cmap", ["#2DC653", "#F8F8F8", "#E63946"]
    )

    data_array = pivot.values.astype(float)
    vmin = np.nanpercentile(data_array, 10)
    vmax = np.nanpercentile(data_array, 90)

    im = ax.imshow(data_array, cmap=cmap, aspect="auto",
                   vmin=vmin, vmax=vmax)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, color=TEXT_COLOUR, fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    yticklabels = [
        f"▶  {t}" if t == highlight_team else t
        for t in pivot.index
    ]
    ax.set_yticklabels(yticklabels, color=TEXT_COLOUR, fontsize=9)

    # Cell annotations
    for r in range(data_array.shape[0]):
        for c in range(data_array.shape[1]):
            val = data_array[r, c]
            if not np.isnan(val):
                ax.text(c, r, f"{val:.1f}", ha="center", va="center",
                        fontsize=8, color="black" if 0.3 < (val - vmin) / (vmax - vmin) < 0.7 else "white")

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Avg PPDA  (↓ = more pressing)", color=TEXT_COLOUR, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOUR)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COLOUR)

    ax.set_title(f"PPDA by 15-min window — all teams  |  {comp}",
                 color=ACCENT, fontsize=15, weight="bold", pad=14)
    ax.tick_params(colors=TEXT_COLOUR)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "rolling_ppda_heatmap_all_teams.pdf")
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out_path
