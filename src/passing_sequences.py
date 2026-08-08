"""
Per-game possession/passing-sequence detection: sequence starts/breaks,
10+ pass sequences, buildup play, shot/goal-ending sequences, and the
resulting "high turnovers" flag.
"""

import pandas as pd

SEQUENCE_MIN_RUN = 5            # consecutive same-team events to count as a sequence start
TEN_PLUS_SEQUENCE_LENGTH = 10
SHOT_TYPES = ["Post", "Attempt Saved", "Miss"]
GOAL_TYPE = "Goal"
DEF_ACTION_TYPES = ["Tackle", "Interception", "Challenge", "Foul", "Clearance"]
FINAL_THIRD_ENTRY_X_THRESHOLD = 85
HIGH_TURNOVER_X_THRESHOLD = 60


def _flag_sequence_starts_and_breaks(df):
    indices_start_sequence = []
    indices_break_sequence = []

    for i in range(len(df) - SEQUENCE_MIN_RUN):
        if all(df.loc[j, "team"] == df.loc[i, "team"] for j in range(i, i + SEQUENCE_MIN_RUN)):
            if not indices_start_sequence or indices_start_sequence[-1] + (SEQUENCE_MIN_RUN - 1) < i:
                indices_start_sequence.append(i)

    for idx in indices_start_sequence:
        current_team = df.loc[idx, "team"]
        for i in range(idx + SEQUENCE_MIN_RUN, len(df)):
            if df.loc[i, "team"] != current_team:
                indices_break_sequence.append(i)
                break

    df["Passing_Sequence_Start"] = False
    df["Passing_Sequence_Disrupted"] = False
    df.loc[indices_start_sequence, "Passing_Sequence_Start"] = True
    df.loc[indices_break_sequence, "Passing_Sequence_Disrupted"] = True
    return df


def _flag_ten_plus_and_endings(df):
    start_index = df.index[df["Passing_Sequence_Start"]].tolist()
    end_index = df.index[df["Passing_Sequence_Disrupted"]].tolist()

    if len(start_index) > len(end_index) - 1:
        end_index.append(len(df))

    df["Ten_plus_pass_sequence_start"] = False
    df["Buildup_play_sequence_start"] = False
    df["Ten_plus_pass_sequence_end"] = False
    df["Buildup_play_sequence_end"] = False

    all_goal_indices, all_shot_indices, all_def_action_indices = [], [], []

    for start, end in zip(start_index, end_index):
        filtered_df = df.loc[start:end]
        if filtered_df.shape[0] > TEN_PLUS_SEQUENCE_LENGTH:
            df.loc[start, "Ten_plus_pass_sequence_start"] = True
            df.loc[end, "Ten_plus_pass_sequence_end"] = True

        all_shot_indices.extend(filtered_df[filtered_df["type"].isin(SHOT_TYPES)].index.tolist())
        all_goal_indices.extend(filtered_df[filtered_df["type"] == GOAL_TYPE].index.tolist())
        all_def_action_indices.extend(filtered_df[filtered_df["type"].isin(DEF_ACTION_TYPES)].index.tolist())

    df["Shot_ending_passing_sequence"] = False
    df["Goal_ending_passing_sequence"] = False
    df["Passing_Sequence_Disrupted_by_def_actions"] = False
    df.loc[all_shot_indices, "Shot_ending_passing_sequence"] = True
    df.loc[all_goal_indices, "Goal_ending_passing_sequence"] = True
    df.loc[all_def_action_indices, "Passing_Sequence_Disrupted_by_def_actions"] = True

    df = df.iloc[:-1, :]

    start_index_10_plus = df.index[df["Ten_plus_pass_sequence_start"]].tolist()
    end_index_10_plus = df.index[df["Ten_plus_pass_sequence_end"]].tolist()

    for start_10, end_10 in zip(start_index_10_plus, end_index_10_plus):
        filtered_df_10_plus = df.loc[start_10:end_10]
        contains_shot_or_goal = filtered_df_10_plus[filtered_df_10_plus["type"].isin(SHOT_TYPES + [GOAL_TYPE])]

        data_df_pass = filtered_df_10_plus[filtered_df_10_plus["type"] == "Pass"].reset_index(drop=True)
        final_third_entry = data_df_pass[
            (data_df_pass["x"] < FINAL_THIRD_ENTRY_X_THRESHOLD)
            & (data_df_pass["endX"] > FINAL_THIRD_ENTRY_X_THRESHOLD)
            & (data_df_pass["endY"] > 19) & (data_df_pass["endY"] < 81)
        ]

        if not contains_shot_or_goal.empty or not final_third_entry.empty:
            df.loc[start_10, "Buildup_play_sequence_start"] = True
            df.loc[end_10, "Buildup_play_sequence_end"] = True

    return df


def flag_passing_sequences(new_data_df, gameid):
    """Run the sequence-detection logic above per game_id and recombine (cell 24)."""
    after_passing_sequence_df = pd.DataFrame()

    for game_id in gameid:
        df = new_data_df[new_data_df["game_id"] == game_id].reset_index(drop=True)
        df = _flag_sequence_starts_and_breaks(df)
        df = _flag_ten_plus_and_endings(df)
        after_passing_sequence_df = pd.concat([after_passing_sequence_df, df], axis=0, ignore_index=True)

    return after_passing_sequence_df


def flag_high_turnovers(after_passing_sequence_df):
    """Flag successful defensive actions won high up the pitch as 'high turnovers' (cell 26)."""
    high_turnovers = after_passing_sequence_df[
        (after_passing_sequence_df["x"] > HIGH_TURNOVER_X_THRESHOLD)
        & (after_passing_sequence_df["Passing_Sequence_Disrupted_by_def_actions"] == True)
        & (after_passing_sequence_df["outcomeType"] == "Successful")
    ]
    high_turnovers = high_turnovers[high_turnovers["type"] != "Foul"]

    after_passing_sequence_df["high_turnovers"] = False
    after_passing_sequence_df.loc[high_turnovers.index.tolist(), "high_turnovers"] = True
    return after_passing_sequence_df
