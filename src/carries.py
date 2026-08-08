"""
Infers ball carries from consecutive same-player/same-team events (Opta data
has no explicit 'carry' event type), flags progressive carries, and rolls
the result up to team and player level.
"""

import numpy as np

from config import (
    CARRY_DEAD_BALL_EVENTS, CARRY_NON_CARRY_EVENTS,
    CARRY_MIN_DISTANCE, CARRY_MAX_TIME_DIFF, PROGRESSIVE_CARRY_DX_THRESHOLD,
)

NEXT_EVENT_COLUMNS = ["playerName", "team", "x", "y", "Total_seconds", "type"]


def add_carry_features(new_data_df):
    """
    Add is_true_dribble, is_carry, progressive_carry (and the underlying
    next-event/movement columns they depend on) to a copy of new_data_df,
    sorted by game/period/time (cell 45).
    """
    df = new_data_df.copy()
    df = df.sort_values(["game_id", "periodId", "Total_seconds"]).reset_index(drop=True)

    df[["next_player", "next_team", "next_x", "next_y", "next_time", "next_type"]] = (
        df.groupby("game_id")[NEXT_EVENT_COLUMNS].shift(-1)
    )

    df["dx"] = df["next_x"] - df["x"]
    df["dy"] = df["next_y"] - df["y"]
    df["distance"] = np.sqrt(df["dx"] ** 2 + df["dy"] ** 2)
    df["time_diff"] = df["next_time"] - df["Total_seconds"]

    df["is_true_dribble"] = df["type"].isin(["TakeOn", "Good Skill"])

    df["is_carry"] = (
        (df["playerName"] == df["next_player"])
        & (df["team"] == df["next_team"])
        & (~df["type"].isin(CARRY_DEAD_BALL_EVENTS))
        & (~df["type"].isin(CARRY_NON_CARRY_EVENTS))
        & (df["distance"] > CARRY_MIN_DISTANCE)
        & (df["time_diff"] >= 0) & (df["time_diff"] <= CARRY_MAX_TIME_DIFF)
    )

    # Assumes attacking direction left -> right (x increasing).
    df["progressive_carry"] = df["is_carry"] & (df["dx"] > PROGRESSIVE_CARRY_DX_THRESHOLD)

    return df


def aggregate_team_carries(teams_new_data_df, df):
    """Merge total/progressive carry counts onto the team table (cell 46)."""
    team_carries = (
        df.groupby("team")
        .agg(Total_Carries=("is_carry", "sum"), Progressive_Carries=("progressive_carry", "sum"))
        .reset_index()
    )
    return teams_new_data_df.merge(team_carries, left_on="Team", right_on="team", how="left").drop(columns=["team"])


def aggregate_player_carries(players_new_data_df, df):
    """Merge total/progressive carry counts onto the player table (cells 47, 49-52)."""
    players_carries = (
        df.groupby(["team", "playerName"])
        .agg(Total_Carries=("is_carry", "sum"), Progressive_Carries=("progressive_carry", "sum"))
        .reset_index()
    )
    players_carries = players_carries[["team", "playerName", "Total_Carries", "Progressive_Carries"]]
    players_carries = players_carries.rename(columns={"team": "Team", "playerName": "Player"})

    players_new_data_df = players_new_data_df.merge(players_carries, on=["Team", "Player"], how="left")
    players_new_data_df = players_new_data_df.fillna(0)
    return players_new_data_df
