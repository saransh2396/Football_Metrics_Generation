"""
Per-game event-sequence flags computed match by match:
- Assisted_Shots: a shot immediately preceded by a pass
- Rapid_Plays: a pass that leads to a shot within the next 5 actions
- Defensive_action_lead_to_counter (+ which team finished the counter,
  + which defensive third it started from)
"""

import numpy as np
import pandas as pd

DEFENSIVE_ACTION_TYPES = ["Tackle", "Interception", "Challenge", "BallRecovery"]
COUNTER_WINDOW_SECONDS = 15
COUNTER_FINISHING_TYPES = ["Miss", "Attempt Saved", "Goal", "ShotOnPost", "Post", "Corner Awarded"]


def _flag_assisted_shots_and_rapid_plays(final_df_game):
    shots_df = final_df_game[final_df_game["is_shot"] == True]
    assisted_shot_indexes = []
    for i in shots_df.index:
        preceding = final_df_game.iloc[i - 1:i, :]
        if preceding["type"].unique()[0] == "Pass":
            assisted_shot_indexes.append(preceding.index)

    final_df_game["Assisted_Shots"] = False
    for idx in assisted_shot_indexes:
        final_df_game.loc[idx, "Assisted_Shots"] = True

    rapid_play_indexes = []
    for pass_idx in final_df_game[final_df_game["type"] == "Pass"].index:
        window = final_df_game.iloc[pass_idx:pass_idx + 5, :]
        if window["is_shot"].any():
            rapid_play_indexes.append(pass_idx)

    final_df_game["Rapid_Plays"] = False
    for idx in rapid_play_indexes:
        final_df_game.loc[idx, "Rapid_Plays"] = True

    return final_df_game


def _flag_defensive_action_counters(final_df_game):
    def_action_df = final_df_game[
        final_df_game["type"].isin(DEFENSIVE_ACTION_TYPES) & (final_df_game["outcomeType"] == "Successful")
    ]
    def_action_indexes = def_action_df.index

    counter_attack_made_by_ca_team = []
    counter_attack_not_made_by_ca_team = []
    full_list_of_def_action = []

    for x in def_action_indexes:
        counter_play_df = final_df_game.loc[final_df_game.index >= x].reset_index(drop=True)
        initial_second = counter_play_df.loc[0, "Total_seconds"]
        counter_starting_team = counter_play_df.loc[0, "team"]

        next_window_df = counter_play_df[
            (counter_play_df["Total_seconds"] >= initial_second)
            & (counter_play_df["Total_seconds"] <= initial_second + COUNTER_WINDOW_SECONDS)
        ].reset_index(drop=True)

        for event_type in next_window_df["type"].unique():
            if event_type in COUNTER_FINISHING_TYPES:
                full_list_of_def_action.append(x)
                finishing_events = next_window_df[next_window_df["type"] == event_type]
                finishing_by_starting_team = finishing_events[finishing_events["team"] == counter_starting_team]
                if finishing_by_starting_team.shape[0] > 0:
                    counter_attack_made_by_ca_team.append(x)
                else:
                    counter_attack_not_made_by_ca_team.append(x)

    final_df_game["Defensive_action_lead_to_counter"] = False
    final_df_game.loc[full_list_of_def_action, "Defensive_action_lead_to_counter"] = True

    final_df_game["counter_attack_made_by_ca_team"] = False
    final_df_game.loc[counter_attack_made_by_ca_team, "counter_attack_made_by_ca_team"] = True

    final_df_game["counter_attack_not_made_by_ca_team"] = False
    final_df_game.loc[counter_attack_not_made_by_ca_team, "counter_attack_not_made_by_ca_team"] = True

    final_df_game["Defensive_action_from_def_3rd_lead_to_counter"] = np.where(
        (final_df_game["Defensive_action_lead_to_counter"]) & (final_df_game["x"] <= 33), True, False)
    final_df_game["Defensive_action_from_mid_3rd_lead_to_counter"] = np.where(
        (final_df_game["Defensive_action_lead_to_counter"]) & (final_df_game["x"] > 33) & (final_df_game["x"] <= 66), True, False)
    final_df_game["Defensive_action_from_att_3rd_lead_to_counter"] = np.where(
        (final_df_game["Defensive_action_lead_to_counter"]) & (final_df_game["x"] > 66), True, False)

    return final_df_game


def add_assisted_shots_rapid_plays_and_counters(final_df, gameid):
    """Run the per-game sequence flagging above for every game_id and recombine (cell 17)."""
    final_final_df = pd.DataFrame()

    for game_id in gameid:
        final_df_game = final_df[final_df["game_id"] == game_id].reset_index(drop=True)
        final_df_game["Total_seconds"] = final_df_game["minute"] * 60 + final_df_game["second"]
        final_df_game = final_df_game.sort_values(by="Total_seconds", ascending=True).reset_index(drop=True)

        final_df_game = _flag_assisted_shots_and_rapid_plays(final_df_game)
        final_df_game = _flag_defensive_action_counters(final_df_game)

        final_final_df = pd.concat([final_final_df, final_df_game], axis=0, ignore_index=True)

    return final_final_df
