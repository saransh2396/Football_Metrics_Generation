"""
Per-match, per-team Field Tilt %, PPDA and pressing / gegenpress metrics,
computed two-teams-at-a-time within each game_id.

The pressing metrics are aggregates of the event-level flags created by
event_sequences._flag_pressing_metrics, so run event_sequences first.
"""

import numpy as np
import pandas as pd

PPDA_X_THRESHOLD = 40
PPDA_DEFENSIVE_ACTION_TYPES = ["Tackle", "Interception", "Challenge", "Foul"]

PRESSING_REQUIRED_COLUMNS = [
    "Pressure_Event", "Pressure_in_Opp_Final_Third", "Possession_Loss", "Time_to_First_Pressure",
    "Regain_Event", "Press_Recovery", "Loss_Recovered_5s_Opp_Half", "Regain_First_Pass_Length",
    "Regain_First_Pass_Forward_m", "Territory_Gain_10s", "Regain_To_Shot_Seconds",
]


def _ratio(a, b, scale=1.0):
    return round(scale * a / b, 2) if b else np.nan


def _mean(series):
    series = series.dropna()
    return round(series.mean(), 2) if len(series) else np.nan


def _team_pressing_metrics(df, team, opp):
    """Pressing metrics for `team` in one game, with `opp` as the opponent."""
    mine = df[df["team"] == team]
    theirs = df[df["team"] == opp]
    opp_pass = theirs["type"] == "Pass"

    pressures = mine["Pressure_Event"]
    p_ft = int(mine["Pressure_in_Opp_Final_Third"].sum())
    n_opp_passes = int(opp_pass.sum())

    losses = int(mine["Possession_Loss"].sum())
    t1p = mine["Time_to_First_Pressure"]

    regains = int(mine["Regain_Event"].sum())
    press_recoveries = int(mine["Press_Recovery"].sum())

    def intensity(period):
        m = pressures[mine["periodId"] == period].sum()
        o = (opp_pass & (theirs["periodId"] == period)).sum()
        return _ratio(m, o)

    out = {
        # 1. Pressures in the opponent's final third (+ normalised per 100 opponent passes)
        "P_FT": p_ft,
        "P_FT_per_100_Opp_Passes": _ratio(p_ft, n_opp_passes, 100),
        # 2. Time to first pressure
        "T1P_Median_s": round(t1p.median(), 2) if t1p.notna().any() else np.nan,
        "T1P_Within_5s_%": _ratio(int((t1p <= 5).sum()), losses, 100),
        # 3. Successful press-recoveries
        "SPR_%": _ratio(press_recoveries, regains, 100),
        "Loss_Recovered_5s_Opp_Half_%": _ratio(int(mine["Loss_Recovered_5s_Opp_Half"].sum()), losses, 100),
        # 4. Pressing intensity (pressures / opponent passes)
        "Press_Intensity": _ratio(int(pressures.sum()), n_opp_passes),
        "Press_Intensity_H1": intensity(1),
        "Press_Intensity_H2": intensity(2),
        # 5. First pass after a press-recovery
        "Regain_First_Pass_Length_m": _mean(mine["Regain_First_Pass_Length"]),
        "Regain_First_Pass_Forward_m": _mean(mine["Regain_First_Pass_Forward_m"]),
        # 7. Regain -> shot, 8. territory gained after a regain
        "Regain_To_Shot_s": _mean(mine["Regain_To_Shot_Seconds"]),
        "Territory_Gain_10s_m": _mean(mine["Territory_Gain_10s"]),
    }

    # 6. High-turnover conversion (needs the HT_* flags from event_sequences)
    if "HT_Led_To_Shot" in mine.columns and "high_turnovers" in mine.columns:
        n_ht = int(mine["high_turnovers"].sum())
        out["HT_Shot_Conversion_%"] = _ratio(int(mine["HT_Led_To_Shot"].sum()), n_ht, 100)
        out["HT_Goal_Conversion_%"] = _ratio(int(mine["HT_Led_To_Goal"].sum()), n_ht, 100)
    else:
        out["HT_Shot_Conversion_%"] = np.nan
        out["HT_Goal_Conversion_%"] = np.nan

    # 9. Opponent sequences disrupted by this team's defensive actions, per opponent sequence
    if ("Passing_Sequence_Disrupted_by_def_actions" in df.columns) and ("Passing_Sequence_Start" in df.columns):
        out["Seq_Disruption_Rate"] = _ratio(
            int(mine["Passing_Sequence_Disrupted_by_def_actions"].sum()),
            int(theirs["Passing_Sequence_Start"].sum()))
    else:
        out["Seq_Disruption_Rate"] = np.nan

    return out


def add_pressing_team_metrics(df, team1, team2):
    """Broadcast each team's pressing metrics onto all rows of that team (same pattern as PPDA)."""
    missing = [c for c in PRESSING_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Pressing flags missing {missing}: run event_sequences.add_assisted_shots_rapid_plays_and_counters first.")

    m1 = _team_pressing_metrics(df, team1, team2)
    m2 = _team_pressing_metrics(df, team2, team1)
    for col in m1:
        df[col] = np.where(df["team"] == team1, m1[col], m2[col])
    return df


def compute_field_tilt_and_ppda(final_final_df, gameid):
    """Add 'Field_Tilt_%', 'PPDA' and the pressing metric columns, computed per game_id (cell 23)."""
    new_data_df = pd.DataFrame()

    for game_id in gameid:
        df = final_final_df[final_final_df["game_id"] == game_id].copy()
        df.rename({"outcome": "outcomeType", "Type": "type", "Team": "team"}, axis=1, inplace=True)
        df["type"] = df["type"].str.strip()

        team1, team2 = df["team"].unique()[0], df["team"].unique()[1]

        # --- Field Tilt % ---
        df_endx_greater = df[(df["endX"] > 80)]
        action_df = df[(df["type"] == "Ball touch") | (df["type"] == "Take On")].reset_index(drop=True)
        action_df = action_df[action_df["x"] > 68]
        field_tilt_df = pd.concat([df_endx_greater, action_df], axis=0, ignore_index=False)

        field_tilt_team1_df = field_tilt_df[field_tilt_df["team"] == team1]
        field_tilt_team2_df = field_tilt_df[field_tilt_df["team"] == team2]
        field_tilt_team1 = round((field_tilt_team1_df.shape[0] / field_tilt_df.shape[0]) * 100, 2)
        field_tilt_team2 = round((field_tilt_team2_df.shape[0] / field_tilt_df.shape[0]) * 100, 2)

        df["Field_Tilt_%"] = np.where(df["team"] == team1, field_tilt_team1, field_tilt_team2)

        # --- PPDA ---
        df_ppda = df[df["x"] > PPDA_X_THRESHOLD].reset_index(drop=True)
        df_ppda_team1 = df_ppda[df_ppda["team"] == team1].reset_index(drop=True)
        df_ppda_team2 = df_ppda[df_ppda["team"] == team2].reset_index(drop=True)

        home_ppda = (
            df_ppda_team2[(df_ppda_team2["type"] == "Pass") & (df_ppda_team1["outcomeType"] == "Successful")]
            .reset_index(drop=True).shape[0]
            / df_ppda_team1[df_ppda_team1["type"].isin(PPDA_DEFENSIVE_ACTION_TYPES)].reset_index(drop=True).shape[0]
        )
        away_ppda = (
            df_ppda_team1[(df_ppda_team1["type"] == "Pass") & (df_ppda_team1["outcomeType"] == "Successful")]
            .reset_index(drop=True).shape[0]
            / df_ppda_team2[df_ppda_team2["type"].isin(PPDA_DEFENSIVE_ACTION_TYPES)].reset_index(drop=True).shape[0]
        )

        df["PPDA"] = np.where(df["team"] == team1, round(home_ppda, 2), round(away_ppda, 2))

        # --- Pressing / gegenpress metrics ---
        df = add_pressing_team_metrics(df, team1, team2)

        new_data_df = pd.concat([new_data_df, df], axis=0, ignore_index=True)

    return new_data_df