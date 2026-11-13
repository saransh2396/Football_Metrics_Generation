"""
Builds the player-level event table (counts, xT, progressive actions, etc.)
and rolls it up into team-level and player-level summary dataframes, then
attaches the per-match metrics (Field Tilt %, PPDA, defensive-counter
metrics, passing-sequence summaries) computed elsewhere.
"""

import numpy as np
import pandas as pd

FINAL_THIRD_X_THRESHOLD = 80
PPA_X_ENTRY_THRESHOLD = 85


def build_player_event_table(after_passing_sequence_df, final_df_pass, event_types):
    """
    Build the player x team base table with event-attempt/success counts,
    shots, xT, final-third passes, PPA, progressive passes/received (cell 29).
    """
    new_data_df = after_passing_sequence_df.copy()

    player_team_pairs = new_data_df[["playerName", "team"]].drop_duplicates().reset_index(drop=True)
    new_new_data_df = player_team_pairs.rename(columns={"playerName": "Player", "team": "Team"})
    pairs = player_team_pairs.values

    def metric_counter_att(event_name):
        df_event = new_data_df[new_data_df["type"] == event_name]
        counts = [df_event[(df_event["playerName"] == p) & (df_event["team"] == t)].shape[0] for p, t in pairs]
        new_new_data_df[f"{event_name}_att"] = counts

    def metric_counter_succ(event_name):
        df_event = new_data_df[(new_data_df["type"] == event_name) & (new_data_df["outcomeType"] == "Successful")]
        counts = [df_event[(df_event["playerName"] == p) & (df_event["team"] == t)].shape[0] for p, t in pairs]
        new_new_data_df[f"{event_name}_succ"] = counts

    for e in event_types:
        metric_counter_att(e)
    for e in event_types:
        metric_counter_succ(e)

    # Shots / SOT
    shots_df = new_data_df[new_data_df["Goal_Mouth_Y"] > 0]
    new_new_data_df["Shot_Att"] = [shots_df[(shots_df["playerName"] == p) & (shots_df["team"] == t)].shape[0] for p, t in pairs]

    sot_df = shots_df[shots_df["type"].isin(["Attempt Saved", "Goal"])]
    new_new_data_df["SOT"] = [sot_df[(sot_df["playerName"] == p) & (sot_df["team"] == t)].shape[0] for p, t in pairs]

    # xT
    new_new_data_df["xT"] = [
        final_df_pass[(final_df_pass["playerName"] == p) & (final_df_pass["team"] == t)]["xT"].sum()
        for p, t in pairs
    ]

    # Passes into the final third
    df_final3rd = final_df_pass[
        (final_df_pass["endX"] > FINAL_THIRD_X_THRESHOLD) & (final_df_pass["xT"] > 0)
        & (final_df_pass["outcomeType"] == "Successful")
    ]
    new_new_data_df["Passes in final 3rd"] = [
        df_final3rd[(df_final3rd["playerName"] == p) & (df_final3rd["team"] == t)].shape[0] for p, t in pairs
    ]

    # Passes into the penalty area (PPA)
    prog_passes = final_df_pass[final_df_pass["xT"] > 0]
    ppa_df = prog_passes[
        (prog_passes["endX"] > prog_passes["x"]) & (prog_passes["x"] < PPA_X_ENTRY_THRESHOLD)
        & (prog_passes["endX"] > PPA_X_ENTRY_THRESHOLD) & (prog_passes["endY"] > 19) & (prog_passes["endY"] < 81)
        & (prog_passes["outcomeType"] == "Successful")
    ]
    new_new_data_df["PPA"] = [ppa_df[(ppa_df["playerName"] == p) & (ppa_df["team"] == t)].shape[0] for p, t in pairs]

    # Progressive passes
    team_df_passes = final_df_pass[final_df_pass["type"] == "Pass"]
    prog_passes = team_df_passes[team_df_passes["xT"] > 0]
    prog_df = prog_passes[(prog_passes["endX"] > prog_passes["x"]) & (prog_passes["outcomeType"] == "Successful")]
    new_new_data_df["Prog_passes"] = [prog_df[(prog_df["playerName"] == p) & (prog_df["team"] == t)].shape[0] for p, t in pairs]

    # Progressive passes received
    final_df_pass["Reciever"] = final_df_pass["playerName"].shift(-1)
    passes_succ = final_df_pass[final_df_pass["outcomeType"] == "Successful"]
    prog_passes = passes_succ[passes_succ["xT"] > 0]
    pr_df = prog_passes[prog_passes["endX"] > prog_passes["x"]]
    new_new_data_df["PrgR"] = [
        pr_df[(pr_df["Reciever"] == p) & (pr_df["team"] == t) & (pr_df["playerName"] != p)].shape[0]
        for p, t in pairs
    ]

    new_new_data_df["Team"] = np.where(new_new_data_df["Team"] == "Man City", "Manchester City", new_new_data_df["Team"])
    new_new_data_df = new_new_data_df[new_new_data_df["Player"] != 0].reset_index(drop=True)

    return new_new_data_df, new_data_df


def add_minutes_played(new_new_data_df, new_data_df):
    """Attach total minutes played per player/team (cell 31)."""
    minutes_per_match = (
        new_data_df.groupby(["playerName", "team", "game_id"])["minute"]
        .agg(lambda x: x.max() - x.min() + 1)
        .reset_index(name="match_minutes")
    )
    total_minutes = (
        minutes_per_match.groupby(["playerName", "team"])["match_minutes"]
        .sum().reset_index(name="Minutes")
        .rename(columns={"playerName": "Player", "team": "Team"})
    )
    return new_new_data_df.merge(total_minutes, on=["Player", "Team"], how="left")


def aggregate_team_and_player(new_new_data_df):
    """Sum the player-level table up to team level, and group it by team+player (cells 33, 34)."""
    teams_new_data_df = new_new_data_df.groupby(["Team"]).sum().reset_index()
    teams_new_data_df = teams_new_data_df.drop(["Player"], axis=1)

    players_new_data_df = new_new_data_df.groupby(["Team", "Player"]).sum().reset_index()

    return teams_new_data_df, players_new_data_df


def add_team_field_tilt_and_ppda(teams_new_data_df, new_data_df):
    """Average each team's per-match Field Tilt % and PPDA onto the team table (cell 38)."""
    field_tilts, ppdas = [], []
    for team in teams_new_data_df["Team"].unique():
        team_df = new_data_df[new_data_df["team"] == team].reset_index(drop=True)
        field_tilts.append(round(np.mean(team_df["Field_Tilt_%"].unique().tolist()), 2))
        ppdas.append(round(np.mean(team_df["PPDA"].unique().tolist()), 2))

    teams_new_data_df["Field_tilt_%"] = field_tilts
    teams_new_data_df["PPDA"] = ppdas
    return teams_new_data_df


def add_defensive_counter_metrics(teams_new_data_df, new_data_df):
    """Count defensive actions that led to a counter-attack, by pitch third (cell 39)."""
    dcamca_df = new_data_df[new_data_df["Defensive_action_lead_to_counter"] == True]
    dcamca_df = dcamca_df[dcamca_df["counter_attack_made_by_ca_team"] == True].reset_index(drop=True)

    rows = []
    for team in teams_new_data_df["Team"].unique():
        team_df = dcamca_df[dcamca_df["team"] == team].reset_index(drop=True)
        rows.append({
            "Team": team,
            "Defensive_action_lead_to_counter": team_df.shape[0],
            "Defensive_action_from_def_3rd_lead_to_counter": team_df[team_df["Defensive_action_from_def_3rd_lead_to_counter"] == True].shape[0],
            "Defensive_action_from_mid_3rd_lead_to_counter": team_df[team_df["Defensive_action_from_mid_3rd_lead_to_counter"] == True].shape[0],
            "Defensive_action_from_att_3rd_lead_to_counter": team_df[team_df["Defensive_action_from_att_3rd_lead_to_counter"] == True].shape[0],
        })

    def_actions_lead_to_counter = pd.DataFrame(rows)
    return pd.merge(teams_new_data_df, def_actions_lead_to_counter, on="Team", how="left")


# def add_team_sequence_summary(teams_new_data_df, new_data_df):
#     """Count passing-sequence/turnover/rapid-play events by team (cell 41)."""
#     flag_dfs = {
#         "Passing_Sequence": new_data_df[new_data_df["Passing_Sequence_Start"] == True],
#         "Buildup_Play_Sequence": new_data_df[new_data_df["Buildup_play_sequence_start"] == True],
#         "Shot_Ending_Passing_Sequence": new_data_df[new_data_df["Shot_ending_passing_sequence"] == True],
#         "Goal_Ending_Passing_Sequence": new_data_df[new_data_df["Goal_ending_passing_sequence"] == True],
#         "High_Turnovers": new_data_df[new_data_df["high_turnovers"] == True],
#         "Rapid_Plays": new_data_df[new_data_df["Rapid_Plays"] == True],
#         "Assisted_Shots": new_data_df[new_data_df["Assisted_Shots"] == True],
#         "Buildup_Play_Sequence_End": new_data_df[new_data_df["Buildup_play_sequence_end"] == True],
#         "Passing_Sequence_Disrupted_by_Def_Actions": new_data_df[new_data_df["Passing_Sequence_Disrupted_by_def_actions"] == True],
#     }
#
#     rows = []
#     for team in teams_new_data_df["Team"].unique():
#         row = {"Team": team}
#         for col_name, flagged_df in flag_dfs.items():
#             row[col_name] = (flagged_df["team"] == team).sum()
#         rows.append(row)
#
#     summary_df = pd.DataFrame(rows)
#     return pd.merge(teams_new_data_df, summary_df, on="Team", how="left")


def add_team_sequence_summary(teams_new_data_df, new_data_df):
    """Summarize passing sequences, turnovers, rapid plays and pressing metrics by team."""

    # 1. Event-based flags
    flag_dfs = {
        "Passing_Sequence": new_data_df[
            new_data_df["Passing_Sequence_Start"] == True
        ],
        "Buildup_Play_Sequence": new_data_df[
            new_data_df["Buildup_play_sequence_start"] == True
        ],
        "Shot_Ending_Passing_Sequence": new_data_df[
            new_data_df["Shot_ending_passing_sequence"] == True
        ],
        "Goal_Ending_Passing_Sequence": new_data_df[
            new_data_df["Goal_ending_passing_sequence"] == True
        ],
        "High_Turnovers": new_data_df[
            new_data_df["high_turnovers"] == True
        ],
        "Rapid_Plays": new_data_df[
            new_data_df["Rapid_Plays"] == True
        ],
        "Assisted_Shots": new_data_df[
            new_data_df["Assisted_Shots"] == True
        ],
        "Buildup_Play_Sequence_End": new_data_df[
            new_data_df["Buildup_play_sequence_end"] == True
        ],
        "Passing_Sequence_Disrupted_by_Def_Actions": new_data_df[
            new_data_df["Passing_Sequence_Disrupted_by_def_actions"] == True
        ],
    }

    # 2. Count sequence and event flags by team
    rows = []

    for team in teams_new_data_df["Team"].unique():
        row = {"Team": team}

        for col_name, flagged_df in flag_dfs.items():
            row[col_name] = (flagged_df["team"] == team).sum()

        rows.append(row)

    summary_df = pd.DataFrame(rows)

    # 3. Additional metrics using SUM
    sum_metrics = [
        "Pressure_Event",
        "Pressure_in_Opp_Final_Third",
        "Possession_Loss",
        "Regain_Event",
        "Press_Recovery",
        "Loss_Recovered_5s_Opp_Half",
    ]

    # 4. Additional metrics using MEAN
    mean_metrics = [
        "Time_to_First_Pressure",
        "Regain_First_Pass_Forward_m",
        "Territory_Gain_10s_m",
        "Regain_To_Shot_s",
        "SPR_%",
        "P_FT_per_100_Opp_Passes",
        "Press_Intensity",
    ]

    # 5. Aggregate metrics by team
    available_sum_metrics = [
        col for col in sum_metrics if col in new_data_df.columns
    ]

    available_mean_metrics = [
        col for col in mean_metrics if col in new_data_df.columns
    ]

    sum_summary = (
        new_data_df.groupby("team")[available_sum_metrics]
        .sum()
        .reset_index()
        .rename(columns={"team": "Team"})
    )

    mean_summary = (
        new_data_df.groupby("team")[available_mean_metrics]
        .mean()
        .reset_index()
        .rename(columns={"team": "Team"})
    )

    # 6. Merge all summaries
    summary_df = summary_df.merge(
        sum_summary, on="Team", how="left"
    )

    summary_df = summary_df.merge(
        mean_summary, on="Team", how="left"
    )

    # 7. Merge with original team dataframe
    teams_new_data_df = teams_new_data_df.merge(
        summary_df, on="Team", how="left"
    )

    return teams_new_data_df


def add_player_sequence_summary(players_new_data_df, new_data_df):
    """Count high turnovers / assisted shots by player (cell 44)."""
    high_turnovers_df = new_data_df[new_data_df["high_turnovers"] == True]
    assisted_shots_df = new_data_df[new_data_df["Assisted_Shots"] == True]

    rows = []
    for player in players_new_data_df["Player"].unique():
        rows.append({
            "Player": player,
            "High_Turnovers": (high_turnovers_df["playerName"] == player).sum(),
            "Assisted_Shots": (assisted_shots_df["playerName"] == player).sum(),
        })

    summary_df = pd.DataFrame(rows)
    return pd.merge(players_new_data_df, summary_df, on="Player", how="left")
