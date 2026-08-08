"""
Load every per-match Scoresway Excel export in a folder, normalise column
names/event types, and run the first cleanup pass.
"""

import os

import numpy as np
import pandas as pd

from src.coordinate_extraction import extract_pass_coordinates, extract_shot_coordinates
from config import EXCLUDED_TYPES_ON_LOAD, EXCLUDED_TYPES_POST_CLEAN, EVENT_TYPE_RENAME


def load_match_files(raw_data_dir):
    """
    Read every Excel file in `raw_data_dir`, tag each row with a game/game_id,
    extract pass/shot coordinates out of the qualifier column, and concatenate
    everything into one events dataframe.

    Returns
    -------
    final_df : pd.DataFrame
    gameid : list  (unique game_id values, in load order)
    competition_name : str  (derived from the folder name, matching the
        original notebook's `comp = os.getcwd().split("\\")[-1]...` logic)
    """
    raw_data_dir = str(raw_data_dir)
    competition_name = os.path.basename(os.path.normpath(raw_data_dir)).split("_scoresway_")[0]

    file_names = os.listdir(raw_data_dir)
    final_df = pd.DataFrame()

    for i, file_name in enumerate(file_names):
        match_event_data = pd.read_excel(os.path.join(raw_data_dir, file_name))

        match_event_data["game"] = file_name[11:-5]
        match_event_data["game"] = match_event_data["game"].str.replace("_", " ", regex=False)
        match_event_data["game_id"] = i

        match_event_data = match_event_data[~match_event_data["typeId"].isin(EXCLUDED_TYPES_ON_LOAD)]

        match_event_data.rename(
            columns={"typeId": "type", "timeMin": "Minute", "timeSec": "Seconds", "outcome": "outcome_type"},
            inplace=True,
        )

        # Pass end coordinates / length, only for Pass events.
        match_event_data[["end_x", "end_y", "pass_length"]] = match_event_data.apply(
            lambda row: pd.Series(extract_pass_coordinates(row["qualifier"])) if row["type"] == "Pass " else pd.Series([None, None, None]),
            axis=1,
        )

        # Goal-mouth coordinates, only for shot events.
        valid_shot_types = ["Attempt Saved ", "Miss ", "Goal "]
        match_event_data[["goal_mouth_y", "goal_mouth_z"]] = match_event_data.apply(
            lambda row: pd.Series(extract_shot_coordinates(row["qualifier"])) if row["type"] in valid_shot_types else pd.Series([None, None]),
            axis=1,
        )

        final_df = pd.concat([final_df, match_event_data], axis=0, ignore_index=True)

    final_df["type"] = final_df["type"].str.strip()
    final_df["is_shot"] = np.where(final_df["type"].isin(["Miss", "Attempt Saved", "Goal"]), True, False)
    final_df["goal_mouth_x"] = 100

    final_df.drop(
        ["timeStamp", "lastModified", "qualifier", "Description", "playerId", "id", "eventId"],
        axis=1, inplace=True,
    )

    gameid = final_df["game_id"].unique().tolist()

    final_df.rename(
        {
            "end_x": "endX", "end_y": "endY", "outcome_type": "outcomeType",
            "goal_mouth_y": "Goal_Mouth_Y", "player": "playerName", "Team": "team",
            "Minute": "minute", "Seconds": "second",
        },
        axis=1, inplace=True,
    )

    final_df["type"] = final_df["type"].replace(r"^\s*$", 0, regex=True).fillna(0)
    final_df = final_df[final_df["type"] != 0].reset_index(drop=True)

    final_df["type"] = final_df["type"].replace(EVENT_TYPE_RENAME)

    columns_to_convert = ["endX", "endY", "pass_length", "Goal_Mouth_Y", "goal_mouth_z"]
    final_df[columns_to_convert] = final_df[columns_to_convert].apply(lambda x: pd.to_numeric(x, errors="coerce"))

    return final_df, gameid, competition_name


def clean_events(final_df):
    """Drop dead/administrative event types and fill remaining NaNs with 0 (cells 6, 7)."""
    final_df = final_df[~final_df["type"].isin(EXCLUDED_TYPES_POST_CLEAN)].reset_index(drop=True)
    final_df = final_df.fillna(0)
    return final_df
