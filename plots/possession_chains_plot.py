"""
Possession Chain Breakdown — Visualisations
============================================
Two plots per team (or comparison view across all teams):

1. Chain-type scatter (touches vs xT_per_touch)
   Each dot is one possession, coloured by chain_type.
   The classification boundaries are drawn as dashed reference lines.
   Instantly shows which quadrant a team's possession catalogue lives in.

2. Chain-type profile bar chart
   Stacked (or grouped) bars showing what share of possessions each team
   classifies as Counter_Attack / Sustained_Buildup / Transitional /
   Unclassified.  A quick way to fingerprint tactical style.
"""

import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from config import (
    COUNTER_MAX_TOUCHES,
    COUNTER_MIN_XT_PER_TOUCH,
    BUILDUP_MIN_TOUCHES,
    BUILDUP_MAX_XT_PER_TOUCH,
)

# ── Colours ──────────────────────────────────────────────────────────────────
CHAIN_COLOURS = {
    "Counter_Attack":     "#E63946",   # vivid red
    "Sustained_Buildup":  "#457B9D",   # steel blue
    "Transitional":       "#F4A261",   # amber
    "Unclassified":       "#ADB5BD",   # neutral grey
}
BACKGROUND   = "#1C1C1C"
TEXT_COLOUR  = "#F0F0F0"
GRID_COLOUR  = "#3A3A3A"
ACCENT       = "#FBC806"


# ──────────────────────────────────────────────────────────────────────────────
# 1.  Scatter: touches vs xT_per_touch
# ──────────────────────────────────────────────────────────────────────────────

def plot_chain_scatter(chain_df: pd.DataFrame, team: str, comp: str,
                       output_dir: str) -> str:
    """
    One dot per possession (filtered to `team`).
    x-axis  = touch_count
    y-axis  = xT_per_touch
    colour  = chain_type
    """
    team_chains = chain_df[chain_df["team"] == team].copy()

    fig, ax = plt.subplots(figsize=(14, 9))
    fig.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    for ctype, colour in CHAIN_COLOURS.items():
        sub = team_chains[team_chains["chain_type"] == ctype]
        ax.scatter(sub["touch_count"], sub["xT_per_touch"],
                   c=colour, label=ctype.replace("_", " "), alpha=0.65,
                   s=60, edgecolors="none")

    # Classification boundary lines
    ax.axvline(COUNTER_MAX_TOUCHES,   color="#E63946", lw=1.2, ls="--",
               label=f"Counter max touches ({COUNTER_MAX_TOUCHES})")
    ax.axhline(COUNTER_MIN_XT_PER_TOUCH, color="#E63946", lw=1.2, ls=":",
               label=f"Counter min xT/touch ({COUNTER_MIN_XT_PER_TOUCH})")
    ax.axvline(BUILDUP_MIN_TOUCHES,   color="#457B9D", lw=1.2, ls="--",
               label=f"Buildup min touches ({BUILDUP_MIN_TOUCHES})")
    ax.axhline(BUILDUP_MAX_XT_PER_TOUCH, color="#457B9D", lw=1.2, ls=":",
               label=f"Buildup max xT/touch ({BUILDUP_MAX_XT_PER_TOUCH})")

    ax.set_xlabel("Touch count per possession", color=TEXT_COLOUR, fontsize=13)
    ax.set_ylabel("xT per touch",               color=TEXT_COLOUR, fontsize=13)
    ax.set_title(f"{team} — Possession Chain Map  |  {comp}",
                 color=ACCENT, fontsize=16, weight="bold", pad=14)

    ax.tick_params(colors=TEXT_COLOUR)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOUR)
    ax.grid(color=GRID_COLOUR, linewidth=0.5)

    legend = ax.legend(fontsize=9, facecolor="#2A2A2A", edgecolor=GRID_COLOUR,
                        labelcolor=TEXT_COLOUR, loc="upper right")

    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team}_chain_scatter.pdf")
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Stacked bar: chain-type profile across all teams
# ──────────────────────────────────────────────────────────────────────────────

def plot_chain_profile_bars(team_chain_df: pd.DataFrame, comp: str,
                             highlight_team: str, output_dir: str) -> str:
    """
    One bar per team showing the share of possessions that fall into each
    chain category.  `highlight_team` is labelled explicitly.
    """
    from src.possession_chains import (
        CHAIN_TYPE_COUNTER, CHAIN_TYPE_BUILDUP,
        CHAIN_TYPE_TRANS, CHAIN_TYPE_OTHER,
    )

    rate_cols = {
        CHAIN_TYPE_COUNTER:  f"{CHAIN_TYPE_COUNTER}_rate_%",
        CHAIN_TYPE_BUILDUP:  f"{CHAIN_TYPE_BUILDUP}_rate_%",
        CHAIN_TYPE_TRANS:    f"{CHAIN_TYPE_TRANS}_rate_%",
        CHAIN_TYPE_OTHER:    f"{CHAIN_TYPE_OTHER}_rate_%",
    }

    # Build rate for Unclassified if not already present
    df = team_chain_df.copy()
    if rate_cols[CHAIN_TYPE_OTHER] not in df.columns:
        for ct in [CHAIN_TYPE_COUNTER, CHAIN_TYPE_BUILDUP, CHAIN_TYPE_TRANS]:
            rc = rate_cols[ct]
            if rc not in df.columns:
                df[rc] = 0
        df[rate_cols[CHAIN_TYPE_OTHER]] = (
            100
            - df[rate_cols[CHAIN_TYPE_COUNTER]]
            - df[rate_cols[CHAIN_TYPE_BUILDUP]]
            - df[rate_cols[CHAIN_TYPE_TRANS]]
        ).clip(lower=0)

    df = df.sort_values(rate_cols[CHAIN_TYPE_COUNTER], ascending=False).reset_index(drop=True)

    teams  = df["Team"].tolist()
    n      = len(teams)
    x      = np.arange(n)
    width  = 0.65

    fig, ax = plt.subplots(figsize=(max(14, n * 0.8), 9))
    fig.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    bottoms = np.zeros(n)
    for ctype, col_name in rate_cols.items():
        vals   = df[col_name].fillna(0).values
        colour = CHAIN_COLOURS[ctype]
        bars   = ax.bar(x, vals, width, bottom=bottoms,
                        color=colour, label=ctype.replace("_", " "), zorder=2)
        bottoms += vals

    # Highlight the focus team
    if highlight_team in teams:
        ht_idx = teams.index(highlight_team)
        ax.annotate(
            highlight_team,
            xy=(ht_idx, 102), xytext=(ht_idx, 108),
            ha="center", fontsize=9, color=ACCENT, weight="bold",
            arrowprops=dict(arrowstyle="-", color=ACCENT, lw=1.2),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(teams, rotation=40, ha="right",
                        color=TEXT_COLOUR, fontsize=9)
    ax.set_ylabel("% of total possessions", color=TEXT_COLOUR, fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_title(f"Possession Chain Profile  |  {comp}",
                 color=ACCENT, fontsize=16, weight="bold", pad=14)
    ax.tick_params(colors=TEXT_COLOUR)
    ax.grid(axis="y", color=GRID_COLOUR, linewidth=0.5, zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOUR)

    ax.legend(fontsize=10, facecolor="#2A2A2A", edgecolor=GRID_COLOUR,
               labelcolor=TEXT_COLOUR, loc="upper right")

    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "chain_profile_all_teams.pdf")
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out_path
