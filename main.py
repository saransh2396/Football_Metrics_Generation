"""
Entry point: runs the full Scoresway event-data pipeline end to end, then
(optionally) generates the single-team visual report.

Run from PyCharm with this file's working directory set to the project
root, or `python main.py` from a terminal in this folder.
"""

import config
from src.data_loader import load_match_files, clean_events
from src.event_sequences import add_assisted_shots_rapid_plays_and_counters, _flag_pressing_metrics
# from src.event_sequences_v1 import _flag_pressing_metrics
from src.xt_model import load_xt_grid, compute_xt, flag_half_space_passes
from src.team_match_metrics import compute_field_tilt_and_ppda, add_pressing_team_metrics
from src.passing_sequences import flag_passing_sequences, flag_high_turnovers
from src.player_aggregation import (
    build_player_event_table, add_minutes_played, aggregate_team_and_player,
    add_team_field_tilt_and_ppda, add_defensive_counter_metrics,
    add_team_sequence_summary, add_player_sequence_summary,
)
from src.carries import add_carry_features, aggregate_team_carries, aggregate_player_carries
from src.sca_gca import add_possession_and_action_flags, build_sca_gca, aggregate_team_sca_gca, aggregate_player_sca_gca
from src.possession_chains import build_possession_chains, join_possession_id_to_passes, summarise_chains_by_team
from src.rolling_ppda import compute_rolling_ppda, average_rolling_ppda_across_games
from src.low_block_index import compute_low_block_index, summarise_low_block_index, label_block_style
from src.exporter import export_team_player_data, export_final_event_data


def build_team_and_player_tables():
    """
    Runs the full data-preparation pipeline (cells 4-72 of the original
    notebook) and returns the final team/player tables plus the
    intermediate dataframes needed for plotting.
    """
    # --- Load & clean raw events ---
    final_df, gameid, comp = load_match_files(config.RAW_MATCH_DATA_DIR)
    final_df = clean_events(final_df)

    # --- Per-game event sequences (assisted shots, rapid plays, counters) ---
    final_final_df = add_assisted_shots_rapid_plays_and_counters(final_df, gameid)
    final_final_df = _flag_pressing_metrics(final_final_df)

    # --- xT model ---
    xt_grid = load_xt_grid(config.XT_GRID_PATH)
    final_df_pass = compute_xt(final_final_df, xt_grid)
    final_df_pass = flag_half_space_passes(final_df_pass, gameid)

    # --- Per-match team metrics (Field Tilt %, PPDA) ---
    new_data_df = compute_field_tilt_and_ppda(final_final_df, gameid)

    # --- Passing sequences & high turnovers ---
    after_passing_sequence_df = flag_passing_sequences(new_data_df, gameid)
    after_passing_sequence_df = flag_high_turnovers(after_passing_sequence_df)
    new_data_df = after_passing_sequence_df  # carries the new flags forward

    # --- Player event table -> team/player aggregates ---
    new_new_data_df, new_data_df = build_player_event_table(
        after_passing_sequence_df, final_df_pass, config.PLAYER_EVENT_TYPES
    )
    new_new_data_df = add_minutes_played(new_new_data_df, new_data_df)
    teams_new_data_df, players_new_data_df = aggregate_team_and_player(new_new_data_df)

    teams_new_data_df = add_team_field_tilt_and_ppda(teams_new_data_df, new_data_df)
    teams_new_data_df = add_defensive_counter_metrics(teams_new_data_df, new_data_df)
    teams_new_data_df = add_team_sequence_summary(teams_new_data_df, new_data_df)
    players_new_data_df = add_player_sequence_summary(players_new_data_df, new_data_df)

    # --- Carries ---
    carry_df = add_carry_features(new_data_df)
    teams_new_data_df = aggregate_team_carries(teams_new_data_df, carry_df)
    players_new_data_df = aggregate_player_carries(players_new_data_df, carry_df)

    # --- Possession id + SCA/GCA ---
    carry_df = add_possession_and_action_flags(carry_df)
    sca_df, gca_df = build_sca_gca(carry_df)
    teams_new_data_df = aggregate_team_sca_gca(teams_new_data_df, sca_df, gca_df)
    players_new_data_df = aggregate_player_sca_gca(players_new_data_df, sca_df, gca_df)

    # ── Possession Chain Breakdown ────────────────────────────────────────────
    # Requires possession_id on both the event stream (carry_df) and the pass df.
    final_df_pass_with_poss = join_possession_id_to_passes(carry_df, final_df_pass)
    chain_df                = build_possession_chains(carry_df, final_df_pass_with_poss)
    team_chain_df           = summarise_chains_by_team(chain_df)

    # ── Rolling PPDA (15-min windows) ────────────────────────────────────────
    window_ppda_df          = compute_rolling_ppda(new_data_df, gameid)
    team_avg_window_ppda_df = average_rolling_ppda_across_games(window_ppda_df)

    # ── Low Block Index ───────────────────────────────────────────────────────
    lbi_by_game_df  = compute_low_block_index(new_data_df, gameid)
    lbi_summary_df  = summarise_low_block_index(lbi_by_game_df)
    lbi_summary_df  = label_block_style(lbi_summary_df)

    return {
        "comp": comp,
        "gameid": gameid,
        "teams_new_data_df": teams_new_data_df,
        "players_new_data_df": players_new_data_df,
        "after_passing_sequence_df": after_passing_sequence_df,
        "final_df_pass": final_df_pass,
        # new metrics
        "chain_df": chain_df,
        "team_chain_df": team_chain_df,
        "window_ppda_df": window_ppda_df,
        "team_avg_window_ppda_df": team_avg_window_ppda_df,
        "lbi_by_game_df": lbi_by_game_df,
        "lbi_summary_df": lbi_summary_df,
    }

if __name__ == "__main__":
    data = build_team_and_player_tables()

    export_team_player_data(
        data["teams_new_data_df"], data["players_new_data_df"], data["comp"], config.ANALYSIS_PIPELINE_DIR
    )

    export_final_event_data(
        data["after_passing_sequence_df"], data["comp"], config.ANALYSIS_PIPELINE_DIR
    )

    # Export new metric tables to CSV alongside the existing ones.
    import os, pandas as pd
    out = config.ANALYSIS_PIPELINE_DIR
    comp = data["comp"]
    data["team_chain_df"].to_csv(os.path.join(out, f"PossessionChains_{comp}.csv"))
    data["team_avg_window_ppda_df"].to_csv(os.path.join(out, f"RollingPPDA_{comp}.csv"))
    data["lbi_summary_df"].to_csv(os.path.join(out, f"LowBlockIndex_{comp}.csv"))

    # Comment this out if you only need the team/player CSVs, not the PDFs.
    #run_team_visual_report(data)
