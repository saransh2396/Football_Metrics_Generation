"""
Tags each event with a possession id, flags dribbles/shots/goals/SCA-eligible
actions, then credits the 1-2 actions before every shot (SCA) and goal (GCA)
to the players/teams involved. Rolled up to team and player level.
"""

import pandas as pd

from config import (
    POSSESSION_BREAK_DEFENSIVE_EVENTS, POSSESSION_BREAK_OTHER_EVENTS,
    SHOT_EVENT_TYPES, SCA_ACTION_FOUL_TYPES, SCA_GCA_LOOKBACK_ACTIONS,
)


def _is_possession_break(prev_row, curr_row):
    return (
        curr_row["team"] != prev_row["team"]
        or prev_row["type"] in POSSESSION_BREAK_DEFENSIVE_EVENTS
        or prev_row["type"] in POSSESSION_BREAK_OTHER_EVENTS
    )


def add_possession_and_action_flags(df):
    """
    Add possession_id, is_dribble, is_shot_event, is_goal_event, and
    is_sca_action to a carry-feature dataframe (cell 55, steps 6-9).
    """
    df["is_dribble"] = df["is_true_dribble"] | df["is_carry"]

    possession_id = 0
    pos_ids = []
    for i in range(len(df)):
        if i == 0:
            possession_id += 1
        elif _is_possession_break(df.loc[i - 1], df.loc[i]):
            possession_id += 1
        pos_ids.append(possession_id)
    df["possession_id"] = pos_ids

    df["is_shot_event"] = df["type"].isin(SHOT_EVENT_TYPES)
    df["is_goal_event"] = df["type"] == "Goal"

    df["is_sca_action"] = (
        (df["type"] == "Pass")
        | (df["is_true_dribble"])
        | (df["is_carry"])
        | (df["type"].isin(SCA_ACTION_FOUL_TYPES))
        | (df["is_shot_event"])
    )

    return df


def _credit_preceding_actions(df, trigger_rows):
    records = []
    for idx, trigger in trigger_rows.iterrows():
        poss, team = trigger["possession_id"], trigger["team"]
        prev_actions = df[
            (df["possession_id"] == poss) & (df["team"] == team)
            & (df.index < idx) & (df["is_sca_action"])
        ].tail(SCA_GCA_LOOKBACK_ACTIONS)

        for _, act in prev_actions.iterrows():
            records.append({
                "team": team,
                "player": act["playerName"],
                "action_type": "Dribble" if act["is_dribble"] else act["type"],
            })
    return pd.DataFrame(records)


def build_sca_gca(df):
    """Build the SCA dataframe (actions before shots) and GCA dataframe (actions before goals) (cell 55, steps 10-11)."""
    sca_df = _credit_preceding_actions(df, df[df["is_shot_event"]])
    gca_df = _credit_preceding_actions(df, df[df["is_goal_event"]])
    return sca_df, gca_df


def aggregate_team_sca_gca(teams_new_data_df, sca_df, gca_df):
    """Merge team-level SCA/GCA counts + per-100-pass/efficiency ratios onto the team table (cell 56)."""
    team_sca = sca_df.groupby("team").size().reset_index(name="SCA")
    team_gca = gca_df.groupby("team").size().reset_index(name="GCA")

    teams_new_data_df = teams_new_data_df.merge(team_sca, left_on="Team", right_on="team", how="left").drop(columns=["team"])
    teams_new_data_df = teams_new_data_df.merge(team_gca, left_on="Team", right_on="team", how="left").drop(columns=["team"])

    teams_new_data_df["SCA_per100Pass"] = teams_new_data_df["SCA"] / teams_new_data_df["Pass_att"] * 100
    teams_new_data_df["GCA_per100Pass"] = teams_new_data_df["GCA"] / teams_new_data_df["Pass_att"] * 100
    teams_new_data_df["GCA_per_SCA"] = teams_new_data_df["GCA"] / teams_new_data_df["SCA"]

    return teams_new_data_df


def aggregate_player_sca_gca(players_new_data_df, sca_df, gca_df):
    """Merge player-level SCA/GCA counts + per-100-pass/efficiency ratios onto the player table (cells 58, 60-68)."""
    players_sca = sca_df.groupby(["team", "player"]).size().reset_index(name="SCA")
    players_gca = gca_df.groupby(["team", "player"]).size().reset_index(name="GCA")

    players_sca = players_sca.rename(columns={"team": "Team", "player": "Player"})
    players_gca = players_gca.rename(columns={"team": "Team", "player": "Player"})

    players_new_data_df = players_new_data_df.merge(players_sca, on=["Team", "Player"], how="left")
    players_new_data_df = players_new_data_df.drop_duplicates(subset=["Player", "Team"])

    players_new_data_df = players_new_data_df.merge(players_gca, on=["Team", "Player"], how="left")
    players_new_data_df = players_new_data_df.drop_duplicates(subset=["Player", "Team"])

    players_new_data_df = players_new_data_df.fillna(0)
    players_new_data_df["SCA_per100Pass"] = players_new_data_df["SCA"] / players_new_data_df["Pass_att"] * 100
    players_new_data_df["GCA_per100Pass"] = players_new_data_df["GCA"] / players_new_data_df["Pass_att"] * 100
    players_new_data_df["GCA_per_SCA"] = players_new_data_df["GCA"] / players_new_data_df["SCA"]
    players_new_data_df = players_new_data_df.fillna(0)

    return players_new_data_df
