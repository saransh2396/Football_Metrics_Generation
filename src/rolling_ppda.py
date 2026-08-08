"""
Rolling PPDA in 15-Minute Windows
===================================
PPDA (Passes Allowed Per Defensive Action) measures pressing intensity.
The classic metric collapses a whole match into one number; this module
slices each match into equal time windows so you can see *when* a team
presses hard (or drops off).

Window definition
-----------------
Events are bucketed by the minute column into windows of width
PPDA_WINDOW_MINUTES (default 15):
    0–14, 15–29, 30–44, 45–59, 60–74, 75–89, 90+

For each window and each team:
    PPDA(team) = opponent_successful_passes_above_x40
                 ─────────────────────────────────────
                 team_def_actions_above_x40

where "above x40" means the opponent is in the team's defensive half
(x > 40 on the Opta 0-100 scale), consistent with the match-level PPDA
in team_match_metrics.py.

A window with zero defensive actions is set to NaN rather than ∞.

Outputs
-------
window_ppda_df
    One row per (game_id, team, window_label).
    Columns: game_id, team, window_label, window_start_min,
             opp_passes, def_actions, PPDA_window.

team_avg_window_ppda_df
    Averaged across all games (useful when data covers many matches):
    one row per (team, window_label).
"""

import numpy as np
import pandas as pd

from config import PPDA_WINDOW_MINUTES, PPDA_WINDOW_X_THRESHOLD

PPDA_DEF_TYPES = ["Tackle", "Interception", "Challenge", "Foul"]

# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def _window_label(start: int) -> str:
    end = start + PPDA_WINDOW_MINUTES - 1
    return f"{start}-{end}'"


def _ppda_for_pair(opp_df: pd.DataFrame, team_df: pd.DataFrame,
                   window_mask_opp, window_mask_team) -> float:
    opp_passes = opp_df.loc[window_mask_opp & (opp_df["type"] == "Pass") &
                             (opp_df["outcomeType"] == "Successful")].shape[0]
    def_actions = team_df.loc[window_mask_team &
                               team_df["type"].isin(PPDA_DEF_TYPES)].shape[0]
    return round(opp_passes / def_actions, 3) if def_actions > 0 else np.nan


# ──────────────────────────────────────────────────────────────────────────────
# public API
# ──────────────────────────────────────────────────────────────────────────────

def compute_rolling_ppda(new_data_df: pd.DataFrame, gameid: list) -> pd.DataFrame:
    """
    Compute per-window PPDA for every game_id and both teams.

    Parameters
    ----------
    new_data_df : event-level dataframe with possession/metric columns.
                  Must have: game_id, team, minute, x, type, outcomeType.
    gameid      : list of unique game_id values.

    Returns
    -------
    window_ppda_df : pd.DataFrame
    """
    records = []

    for game_id in gameid:
        df = new_data_df[new_data_df["game_id"] == game_id]
        teams = df["team"].unique()
        if len(teams) < 2:
            continue
        team1, team2 = teams[0], teams[1]

        # Restrict to the zone where PPDA is meaningful (opponent's half > x40)
        df_zone = df[df["x"] > PPDA_WINDOW_X_THRESHOLD]
        t1_zone = df_zone[df_zone["team"] == team1]
        t2_zone = df_zone[df_zone["team"] == team2]

        max_min = int(df["minute"].max()) + 1
        window_starts = list(range(0, max_min, PPDA_WINDOW_MINUTES))

        for start in window_starts:
            end = start + PPDA_WINDOW_MINUTES
            label = _window_label(start)

            m1 = t1_zone["minute"].between(start, end - 1)
            m2 = t2_zone["minute"].between(start, end - 1)

            # team1 PPDA = team2's opp passes / team1's def actions
            ppda_t1 = _ppda_for_pair(t2_zone, t1_zone, m2, m1)
            # team2 PPDA = team1's opp passes / team2's def actions
            ppda_t2 = _ppda_for_pair(t1_zone, t2_zone, m1, m2)

            for team, ppda_val, opp_zone, def_zone, m_opp, m_def in [
                (team1, ppda_t1, t2_zone, t1_zone, m2, m1),
                (team2, ppda_t2, t1_zone, t2_zone, m1, m2),
            ]:
                opp_passes  = opp_zone.loc[m_opp & (opp_zone["type"] == "Pass") &
                                           (opp_zone["outcomeType"] == "Successful")].shape[0]
                def_actions = def_zone.loc[m_def & def_zone["type"].isin(PPDA_DEF_TYPES)].shape[0]

                records.append({
                    "game_id":         game_id,
                    "team":            team,
                    "window_label":    label,
                    "window_start_min": start,
                    "opp_passes":      opp_passes,
                    "def_actions":     def_actions,
                    "PPDA_window":     ppda_val,
                })

    return pd.DataFrame(records)


def average_rolling_ppda_across_games(window_ppda_df: pd.DataFrame) -> pd.DataFrame:
    """
    Average PPDA_window across all games per (team, window_label).
    Windows with no data (NaN) are excluded from the average.
    """
    return (
        window_ppda_df
        .groupby(["team", "window_label", "window_start_min"])
        .agg(
            avg_PPDA_window  = ("PPDA_window",  "mean"),
            avg_opp_passes   = ("opp_passes",   "mean"),
            avg_def_actions  = ("def_actions",  "mean"),
            n_games          = ("game_id",       "count"),
        )
        .reset_index()
        .sort_values(["team", "window_start_min"])
        .rename(columns={"team": "Team"})
    )
