"""
Low Block Index — Visualisations
==================================
Three plots:

1. Defensive-thirds stacked bar (all teams)
   Shows Def3rd% / Mid3rd% / Att3rd% per team, sorted by Low_Block_Index.
   Colour gradient from deep (red) to high-press (green) immediately
   communicates how far up the pitch each team operates defensively.

2. LBI scatter with Block_Style labels (all teams)
   x = Avg_Def_Action_X,  y = Low_Block_Index.
   (They're perfectly inversely correlated by definition, so this chart is
   really about making the absolute geographic position easy to read.)
   Labelled regions: "Defending Deep", "Mid-Block", "High Press".

3. Per-game LBI trend for a single team
   Line across matches to show whether a team's defensive shape
   tightened or opened up over the season.
"""

import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

BACKGROUND  = "#1C1C1C"
TEXT_COLOUR = "#F0F0F0"
GRID_COLOUR = "#3A3A3A"
ACCENT      = "#FBC806"

THIRD_COLOURS = {
    "Def_Actions_Def3rd_Pct": "#E63946",    # deep red  = own third
    "Def_Actions_Mid3rd_Pct": "#F4A261",    # amber     = middle
    "Def_Actions_Att3rd_Pct": "#2DC653",    # green     = attacking third
}
THIRD_LABELS = {
    "Def_Actions_Def3rd_Pct": "Defensive third",
    "Def_Actions_Mid3rd_Pct": "Middle third",
    "Def_Actions_Att3rd_Pct": "Attacking third",
}

STYLE_COLOURS = {
    "Low Block":  "#E63946",
    "Mid Block":  "#F4A261",
    "High Press": "#2DC653",
}


# ──────────────────────────────────────────────────────────────────────────────
# 1. Defensive-thirds stacked bar — all teams
# ──────────────────────────────────────────────────────────────────────────────

def plot_defensive_thirds_bar(lbi_summary_df: pd.DataFrame,
                               comp: str, highlight_team: str,
                               output_dir: str) -> str:
    """
    Stacked bar: each team's % of defensive actions by pitch third.
    Sorted highest LBI (deepest) → lowest.
    """
    df = lbi_summary_df.sort_values("Low_Block_Index", ascending=False).reset_index(drop=True)
    teams  = df["Team"].tolist()
    n      = len(teams)
    x      = np.arange(n)
    width  = 0.65

    fig, ax = plt.subplots(figsize=(max(14, n * 0.9), 9))
    fig.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    bottoms = np.zeros(n)
    for col, colour in THIRD_COLOURS.items():
        vals = df[col].fillna(0).values
        ax.bar(x, vals, width, bottom=bottoms, color=colour,
               label=THIRD_LABELS[col], zorder=2)
        # value labels inside bars where there is room
        for xi, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 5:
                ax.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center",
                        color="white", fontsize=7.5, weight="bold")
        bottoms += vals

    # LBI annotation on top of each bar
    for xi, (team, lbi) in enumerate(zip(teams, df["Low_Block_Index"])):
        colour = ACCENT if team == highlight_team else TEXT_COLOUR
        ax.text(xi, 101, f"LBI {lbi:.0f}", ha="center", va="bottom",
                color=colour, fontsize=8, weight="bold" if team == highlight_team else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(teams, rotation=40, ha="right", color=TEXT_COLOUR, fontsize=9)
    ax.set_ylabel("% of defensive actions", color=TEXT_COLOUR, fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_title(f"Defensive Action Distribution by Pitch Third  |  {comp}",
                 color=ACCENT, fontsize=15, weight="bold", pad=14)
    ax.tick_params(colors=TEXT_COLOUR)
    ax.grid(axis="y", color=GRID_COLOUR, linewidth=0.5, zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOUR)

    ax.legend(fontsize=10, facecolor="#2A2A2A", edgecolor=GRID_COLOUR,
               labelcolor=TEXT_COLOUR, loc="upper right")

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "lbi_defensive_thirds_bar.pdf")
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# 2. LBI scatter — block style comparison across teams
# ──────────────────────────────────────────────────────────────────────────────

def plot_lbi_scatter(lbi_summary_df: pd.DataFrame,
                      comp: str, highlight_team: str,
                      output_dir: str) -> str:
    """
    Scatter: x = Avg_Def_Action_X,  y = Def_Actions_Own_Half_Pct.
    Colour = Block_Style.  Size ∝ Low_Block_Index.
    Reference vertical bands mark the pitch thirds.
    """
    df = lbi_summary_df.copy()
    if "Block_Style" not in df.columns:
        from src.low_block_index import label_block_style
        df = label_block_style(df)

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    # Pitch third reference bands
    ax.axvspan(0,  33, color="#E6394615", zorder=0)
    ax.axvspan(33, 66, color="#F4A26115", zorder=0)
    ax.axvspan(66, 100, color="#2DC65315", zorder=0)
    for x_val, label in [(16.5, "Def third"), (49.5, "Mid third"), (83, "Att third")]:
        ax.text(x_val, 102, label, ha="center", color=GRID_COLOUR,
                fontsize=8, style="italic")

    for style, colour in STYLE_COLOURS.items():
        sub = df[df["Block_Style"] == style]
        sizes = (sub["Low_Block_Index"] + 10) * 4
        ax.scatter(sub["Avg_Def_Action_X"], sub["Def_Actions_Own_Half_Pct"],
                   c=colour, s=sizes, alpha=0.80, edgecolors="white",
                   linewidths=0.5, label=style, zorder=3)

    # Label every dot
    for _, row in df.iterrows():
        is_ht = row["Team"] == highlight_team
        ax.annotate(
            row["Team"],
            (row["Avg_Def_Action_X"], row["Def_Actions_Own_Half_Pct"]),
            textcoords="offset points", xytext=(6, 4),
            color=ACCENT if is_ht else TEXT_COLOUR,
            fontsize=7.5, weight="bold" if is_ht else "normal",
        )

    ax.set_xlabel("Avg defensive action x-coordinate  (→ further up pitch)",
                   color=TEXT_COLOUR, fontsize=12)
    ax.set_ylabel("% of def actions in own half",
                   color=TEXT_COLOUR, fontsize=12)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    ax.set_title(f"Low Block Index — Block Style Comparison  |  {comp}",
                 color=ACCENT, fontsize=15, weight="bold", pad=14)
    ax.tick_params(colors=TEXT_COLOUR)
    ax.grid(color=GRID_COLOUR, linewidth=0.5, zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOUR)

    ax.legend(fontsize=10, facecolor="#2A2A2A", edgecolor=GRID_COLOUR,
               labelcolor=TEXT_COLOUR, markerscale=0.8)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "lbi_block_style_scatter.pdf")
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# 3. Single-team per-game LBI trend
# ──────────────────────────────────────────────────────────────────────────────

def plot_team_lbi_trend(lbi_by_game_df: pd.DataFrame, team: str,
                         comp: str, output_dir: str) -> str:
    """
    Line chart of Low_Block_Index per match for `team`.
    Helps coaches spot if the team defended deeper in specific matches.
    """
    team_df = (
        lbi_by_game_df[lbi_by_game_df["team"] == team]
        .sort_values("game_id")
        .reset_index(drop=True)
    )

    season_avg = team_df["Low_Block_Index"].mean()
    x_vals     = np.arange(len(team_df))

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    ax.plot(x_vals, team_df["Low_Block_Index"], color=ACCENT,
            lw=2.5, marker="o", ms=8, zorder=3)

    # Colour-fill based on whether LBI is above / below average
    ax.axhline(season_avg, color="#457B9D", lw=1.5, ls="--",
               label=f"Season avg LBI = {season_avg:.1f}")
    ax.fill_between(x_vals, team_df["Low_Block_Index"], season_avg,
                     where=(team_df["Low_Block_Index"] >= season_avg),
                     color="#E63946", alpha=0.25, label="Deeper than avg")
    ax.fill_between(x_vals, team_df["Low_Block_Index"], season_avg,
                     where=(team_df["Low_Block_Index"] < season_avg),
                     color="#2DC653", alpha=0.25, label="Higher than avg")

    # Annotate each point with Avg_Def_Action_X
    for i, row in team_df.iterrows():
        ax.text(x_vals[i], row["Low_Block_Index"] + 0.8,
                f"x={row['Avg_Def_Action_X']:.0f}", ha="center",
                color=TEXT_COLOUR, fontsize=7.5)

    ax.set_xticks(x_vals)
    ax.set_xticklabels([f"M{g+1}" for g in x_vals], color=TEXT_COLOUR, fontsize=10)
    ax.set_ylabel("Low Block Index  (↑ = deeper block)", color=TEXT_COLOUR, fontsize=12)
    ax.set_title(f"{team} — Low Block Index per match  |  {comp}",
                 color=ACCENT, fontsize=15, weight="bold", pad=14)
    ax.tick_params(colors=TEXT_COLOUR)
    ax.grid(color=GRID_COLOUR, linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOUR)

    ax.legend(fontsize=9, facecolor="#2A2A2A", edgecolor=GRID_COLOUR,
               labelcolor=TEXT_COLOUR)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team}_lbi_trend.pdf")
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out_path
