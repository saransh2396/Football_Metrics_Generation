"""
Entry point: runs the full Scoresway event-data pipeline end to end, then
(optionally) generates the single-team visual report.

Run from PyCharm with this file's working directory set to the project
root, or `python main.py` from a terminal in this folder.
"""

import config
from src.data_loader import load_match_files, clean_events
from src.event_sequences import add_assisted_shots_rapid_plays_and_counters
from src.xt_model import load_xt_grid, compute_xt, flag_half_space_passes
from src.team_match_metrics import compute_field_tilt_and_ppda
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

# from plots.passing_network import plot_team_passing_network
# from plots.xt_zone import plot_xt_zone
# from plots.pass_heatmap import plot_pass_heatmap
# from plots.shots_map import plot_shots_map, plot_shots_against_map
# from plots.pressure_map import plot_pressure_map
# from plots.turnovers_map import plot_high_turnovers_map, plot_corner_end_locations
# from plots.defensive_actions_map import plot_all_defensive_action_heatmaps
# from plots.metrics_comparison import plot_metrics_comparison
# from plots.possession_chains_plot import plot_chain_scatter, plot_chain_profile_bars
# from plots.rolling_ppda_plot import plot_team_rolling_ppda, plot_rolling_ppda_heatmap
# from plots.low_block_plot import plot_defensive_thirds_bar, plot_lbi_scatter, plot_team_lbi_trend
# from plots.pdf_utils import merge_pdfs_in_directory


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


# def run_team_visual_report(data, team=None, output_dir=None):
#     """
#     Generates the single-team visual report (cells 81-96 + the PDF merge in
#     cells 97-100) for `team` and merges every PDF produced into one file.
#     """
#     team = team or config.TEAM
#     comp = data["comp"]
#     output_dir = output_dir or config.TOURNAMENT_OUTPUT_DIR
#     after_passing_sequence_df = data["after_passing_sequence_df"]
#     final_df_pass = data["final_df_pass"]
#     teams_new_data_df = data["teams_new_data_df"]
#
#     plot_team_passing_network(after_passing_sequence_df, team, comp, output_dir)
#     plot_xt_zone(final_df_pass, team, comp, output_dir)
#     plot_pass_heatmap(final_df_pass, team, output_dir)
#     plot_shots_map(after_passing_sequence_df, team, comp, output_dir)
#     plot_shots_against_map(after_passing_sequence_df, team, comp, output_dir)
#     plot_pressure_map(after_passing_sequence_df, team, comp, output_dir)
#     plot_high_turnovers_map(after_passing_sequence_df, team, comp, output_dir)
#     plot_corner_end_locations(after_passing_sequence_df, team, output_dir)
#     plot_all_defensive_action_heatmaps(after_passing_sequence_df, team, comp, output_dir)
#     plot_metrics_comparison(teams_new_data_df, team, comp, output_dir)
#
#     # ── New metric visuals ────────────────────────────────────────────────────
#     # Possession chain breakdown
#     plot_chain_scatter(data["chain_df"], team, comp, output_dir)
#     plot_chain_profile_bars(data["team_chain_df"], comp, team, output_dir)
#
#     # Rolling PPDA
#     plot_team_rolling_ppda(data["window_ppda_df"], team, comp, output_dir)
#     plot_rolling_ppda_heatmap(data["team_avg_window_ppda_df"], comp, team, output_dir)
#
#     # Low Block Index
#     plot_defensive_thirds_bar(data["lbi_summary_df"], comp, team, output_dir)
#     plot_lbi_scatter(data["lbi_summary_df"], comp, team, output_dir)
#     plot_team_lbi_trend(data["lbi_by_game_df"], team, comp, output_dir)
#
#     merge_pdfs_in_directory(output_dir, f"{team}_event_analysis_{comp}.pdf")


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
