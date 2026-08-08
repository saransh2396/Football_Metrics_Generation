"""
Expected threat (xT) lookup for every pass, plus a flag for successful,
threat-creating passes played from the right/left half-spaces.
"""

import numpy as np
import pandas as pd


def load_xt_grid(xt_grid_path):
    """Read the Opta-style xT grid CSV and return it as a 2D numpy array."""
    xt = pd.read_csv(xt_grid_path, header=None)
    return np.array(xt)


def compute_xt(final_final_df, xt_grid):
    """
    Bin every pass's start/end coordinates into the xT grid and compute the
    xT value added (cell 19). Returns only Pass-type events.
    """
    xt_rows, xt_cols = xt_grid.shape
    final_df_pass = final_final_df[final_final_df["type"] == "Pass"].reset_index(drop=True)

    final_df_pass["x1_bin"] = pd.cut(final_df_pass["x"], bins=xt_cols, labels=False, include_lowest=True)
    final_df_pass["y1_bin"] = pd.cut(final_df_pass["y"], bins=xt_rows, labels=False, include_lowest=True)
    final_df_pass["x2_bin"] = pd.cut(final_df_pass["endX"], bins=xt_cols, labels=False, include_lowest=True)
    final_df_pass["y2_bin"] = pd.cut(final_df_pass["endY"], bins=xt_rows, labels=False, include_lowest=True)

    final_df_pass = final_df_pass.dropna(subset=["x1_bin", "y1_bin", "x2_bin", "y2_bin"])
    final_df_pass[["x1_bin", "y1_bin", "x2_bin", "y2_bin"]] = (
        final_df_pass[["x1_bin", "y1_bin", "x2_bin", "y2_bin"]].astype(int)
    )

    final_df_pass["start_zone_value"] = xt_grid[final_df_pass["y1_bin"], final_df_pass["x1_bin"]]
    final_df_pass["end_zone_value"] = xt_grid[final_df_pass["y2_bin"], final_df_pass["x2_bin"]]
    final_df_pass["xT"] = final_df_pass["end_zone_value"] - final_df_pass["start_zone_value"]

    return final_df_pass


def flag_half_space_passes(final_df_pass, gameid):
    """
    Flag successful, positive-xT passes played from the right/left
    half-spaces (x in 50-84, y in 19-37 for RHS / 63-81 for LHS) (cell 22).
    """
    final_final_df_pass = pd.DataFrame()

    for game_id in gameid:
        final_df_game = final_df_pass[final_df_pass["game_id"] == game_id].reset_index(drop=True)
        team_df_passes = final_df_game.sort_values(by="Total_seconds", ascending=True).reset_index(drop=True)

        right_half_space = team_df_passes[
            (team_df_passes["x"] < 84) & (team_df_passes["x"] > 50)
            & (team_df_passes["y"] > 19) & (team_df_passes["y"] < 37)
        ]
        right_half_space = right_half_space[right_half_space["xT"] > 0]
        right_half_space_succ = right_half_space[right_half_space["outcomeType"] == "Successful"]

        left_half_space = team_df_passes[
            (team_df_passes["x"] < 84) & (team_df_passes["x"] > 50)
            & (team_df_passes["y"] > 63) & (team_df_passes["y"] < 81)
        ]
        left_half_space = left_half_space[left_half_space["xT"] > 0]
        left_half_space_succ = left_half_space[left_half_space["outcomeType"] == "Successful"]

        final_df_game["Pass_from_RHS"] = False
        final_df_game.loc[right_half_space_succ.index, "Pass_from_RHS"] = True

        final_df_game["Pass_from_LHS"] = False
        final_df_game.loc[left_half_space_succ.index, "Pass_from_LHS"] = True

        final_final_df_pass = pd.concat([final_final_df_pass, final_df_game], axis=0, ignore_index=True)

    return final_final_df_pass
