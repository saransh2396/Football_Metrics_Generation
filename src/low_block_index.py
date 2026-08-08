"""
Low Block Index
===============
A team that sits deep in a low block will win its defensive duels much
closer to its own goal than a team that presses high.  This module
quantifies that with three complementary measures, all derived from the
x-coordinate of defensive actions (Tackles, Interceptions, Challenges,
BallRecovery, Clearances, Aerial wins):

Low_Block_Index (LBI)
    Primary metric.  Scale 0–100 where **100 = deepest possible block**
    and 0 = ultra-high press.

    LBI = 100 − avg_def_action_x

    Because Opta coordinates run 0 (own goal) → 100 (opponent goal),
    a low average x means defending deep → high LBI.

Avg_Def_Action_X
    Raw average x-position of all successful defensive actions.
    Easier to interpret geographically (Opta thirds: 0-33 / 33-66 / 66-100).

Def_Action_Pitch_Third
    Categorical label derived from Avg_Def_Action_X:
      "Defensive third"  x ≤ 33
      "Middle third"     33 < x ≤ 66
      "Attacking third"  x > 66

Def_Actions_Def3rd_Pct / Mid3rd_Pct / Att3rd_Pct
    What percentage of all defensive actions occurred in each third.
    Useful for decomposing the headline LBI.

Blocks below midfield (x < 50): how many / what share of def actions
    happened in the team's own half.

Per-game granularity is preserved so coaches can compare across matches.

Outputs
-------
lbi_by_game_df   – per (game_id, team) row
lbi_summary_df   – averaged across games, per team
"""

import numpy as np
import pandas as pd

from config import LOW_BLOCK_DEF_ACTION_TYPES, LOW_BLOCK_SUCCESSFUL_ONLY


# ──────────────────────────────────────────────────────────────────────────────
# internals
# ──────────────────────────────────────────────────────────────────────────────

def _pitch_third(x: float) -> str:
    if x <= 33:
        return "Defensive third"
    if x <= 66:
        return "Middle third"
    return "Attacking third"


# ──────────────────────────────────────────────────────────────────────────────
# public API
# ──────────────────────────────────────────────────────────────────────────────

def compute_low_block_index(new_data_df: pd.DataFrame, gameid: list) -> pd.DataFrame:
    """
    Compute the Low Block Index for every (game_id, team) pair.

    Parameters
    ----------
    new_data_df : event-level dataframe.
                  Must have: game_id, team, type, outcomeType, x.
    gameid      : list of unique game_id values.

    Returns
    -------
    lbi_by_game_df : pd.DataFrame – one row per (game_id, team).
    """
    records = []

    for game_id in gameid:
        df = new_data_df[new_data_df["game_id"] == game_id]

        for team in df["team"].unique():
            team_df = df[df["team"] == team]

            # Filter to defensive actions
            def_mask = team_df["type"].isin(LOW_BLOCK_DEF_ACTION_TYPES)
            if LOW_BLOCK_SUCCESSFUL_ONLY:
                def_mask = def_mask & (team_df["outcomeType"] == "Successful")

            def_df = team_df[def_mask]
            n_total = len(def_df)

            if n_total == 0:
                records.append({
                    "game_id": game_id, "team": team,
                    "n_def_actions": 0,
                    "Avg_Def_Action_X": np.nan,
                    "Low_Block_Index": np.nan,
                    "Def_Action_Pitch_Third": np.nan,
                    "Def_Actions_Def3rd_Pct": np.nan,
                    "Def_Actions_Mid3rd_Pct": np.nan,
                    "Def_Actions_Att3rd_Pct": np.nan,
                    "Def_Actions_Own_Half_Pct": np.nan,
                })
                continue

            avg_x = def_df["x"].mean()
            lbi   = round(100 - avg_x, 2)

            def3rd  = (def_df["x"] <= 33).sum()
            mid3rd  = ((def_df["x"] > 33) & (def_df["x"] <= 66)).sum()
            att3rd  = (def_df["x"] > 66).sum()
            own_half = (def_df["x"] < 50).sum()

            records.append({
                "game_id":                  game_id,
                "team":                     team,
                "n_def_actions":            n_total,
                "Avg_Def_Action_X":         round(avg_x, 2),
                "Low_Block_Index":          lbi,
                "Def_Action_Pitch_Third":   _pitch_third(avg_x),
                "Def_Actions_Def3rd_Pct":  round(def3rd  / n_total * 100, 2),
                "Def_Actions_Mid3rd_Pct":  round(mid3rd  / n_total * 100, 2),
                "Def_Actions_Att3rd_Pct":  round(att3rd  / n_total * 100, 2),
                "Def_Actions_Own_Half_Pct": round(own_half / n_total * 100, 2),
            })

    return pd.DataFrame(records)


def summarise_low_block_index(lbi_by_game_df: pd.DataFrame) -> pd.DataFrame:
    """
    Average LBI metrics across all games per team.

    Returns
    -------
    lbi_summary_df : pd.DataFrame – one row per team.
    """
    return (
        lbi_by_game_df
        .groupby("team")
        .agg(
            n_games                   = ("game_id",                "count"),
            Avg_Def_Action_X          = ("Avg_Def_Action_X",       "mean"),
            Low_Block_Index           = ("Low_Block_Index",         "mean"),
            Def_Actions_Def3rd_Pct   = ("Def_Actions_Def3rd_Pct",  "mean"),
            Def_Actions_Mid3rd_Pct   = ("Def_Actions_Mid3rd_Pct",  "mean"),
            Def_Actions_Att3rd_Pct   = ("Def_Actions_Att3rd_Pct",  "mean"),
            Def_Actions_Own_Half_Pct = ("Def_Actions_Own_Half_Pct","mean"),
        )
        .round(2)
        .reset_index()
        .rename(columns={"team": "Team"})
        .sort_values("Low_Block_Index", ascending=False)
    )


def label_block_style(lbi_summary_df: pd.DataFrame,
                      high_block_threshold: float = 35.0,
                      low_block_threshold:  float = 60.0) -> pd.DataFrame:
    """
    Add a human-readable Block_Style column to lbi_summary_df.
        LBI < high_block_threshold  → "High Press"
        LBI > low_block_threshold   → "Low Block"
        otherwise                   → "Mid Block"
    """
    def _style(lbi):
        if lbi < high_block_threshold:
            return "High Press"
        if lbi > low_block_threshold:
            return "Low Block"
        return "Mid Block"

    lbi_summary_df = lbi_summary_df.copy()
    lbi_summary_df["Block_Style"] = lbi_summary_df["Low_Block_Index"].apply(_style)
    return lbi_summary_df
