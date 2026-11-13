"""
Per-match, per-team Field Tilt % and PPDA, computed two-teams-at-a-time
within each game_id.
"""

import numpy as np
import pandas as pd

PPDA_X_THRESHOLD = 40
PPDA_DEFENSIVE_ACTION_TYPES = ["Tackle", "Interception", "Challenge", "Foul"]


def compute_field_tilt_and_ppda(final_final_df, gameid):
    """Add 'Field_Tilt_%' and 'PPDA' columns, computed per game_id (cell 23)."""
    new_data_df = pd.DataFrame()

    for game_id in gameid:
        df = final_final_df[final_final_df["game_id"] == game_id]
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

        new_data_df = pd.concat([new_data_df, df], axis=0, ignore_index=True)

    return new_data_df
