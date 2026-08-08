"""Per-team, per-match passing network grid (one subplot per match)."""

import math
import os

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from mplsoccer import Pitch


def plot_team_passing_network(after_passing_sequence_df, team, comp, output_dir):
    """Draw one passing-network subplot per match for `team` and save as a PDF (cell 81)."""
    team_matches_df = after_passing_sequence_df[after_passing_sequence_df["team"] == team].reset_index(drop=True)
    match_ids = team_matches_df["game_id"].unique().tolist()
    num_matches = len(match_ids)

    n = math.ceil(math.sqrt(num_matches))
    nrows, ncols = n, n

    pitch = Pitch(pitch_type="opta", pitch_color="#27B1A4", line_color="#FBC806")
    fig, axs = pitch.grid(
        nrows=nrows, ncols=ncols, figheight=40,
        endnote_height=0.03, endnote_space=0, axis=False,
        title_height=0.08, grid_height=0.88, grid_width=0.99, space=0.07,
    )
    fig.set_facecolor("#22312b")
    axs_flat = axs["pitch"].flat

    for idx, ax in enumerate(axs_flat):
        if idx >= num_matches:
            ax.axis("off")
            continue

        data = after_passing_sequence_df[after_passing_sequence_df["game_id"] == match_ids[idx]].reset_index(drop=True)
        match_team_df = data[data["team"] == team].copy()
        match_name = match_team_df["game"].unique()[0]

        match_team_df["Reciever"] = match_team_df["playerName"].shift(-1)
        match_team_df = match_team_df.iloc[1:, :].reset_index(drop=True)

        sub_idx = match_team_df.loc[match_team_df["type"] == "SubstitutionOn"].index
        sub = sub_idx[0] if len(sub_idx) > 0 else len(match_team_df)

        mask_team = (match_team_df.type == "Pass") & (match_team_df.index < sub)
        team_df_pass = match_team_df.loc[mask_team, ["x", "y", "endX", "endY", "playerName", "Reciever"]].reset_index(drop=True)

        team_df_pass["playerName"] = team_df_pass["playerName"].apply(lambda x: str(x).split()[-1])
        team_df_pass["Reciever"] = team_df_pass["Reciever"].apply(lambda x: str(x).split()[-1])

        scatter_df = pd.DataFrame()
        for i, name in enumerate(team_df_pass["playerName"].unique()):
            passx = team_df_pass.loc[team_df_pass["playerName"] == name]["x"].to_numpy()
            recx = team_df_pass.loc[team_df_pass["Reciever"] == name]["endX"].to_numpy()
            passy = team_df_pass.loc[team_df_pass["playerName"] == name]["y"].to_numpy()
            recy = team_df_pass.loc[team_df_pass["Reciever"] == name]["endY"].to_numpy()

            scatter_df.at[i, "playerName"] = name
            scatter_df.at[i, "x"] = np.mean(np.concatenate([passx, recx]))
            scatter_df.at[i, "y"] = np.mean(np.concatenate([passy, recy]))
            scatter_df.at[i, "no"] = team_df_pass.loc[team_df_pass["playerName"] == name].shape[0]

        scatter_df["marker_size"] = scatter_df["no"] / scatter_df["no"].max() * 1500

        team_df_pass["pair_key"] = team_df_pass.apply(lambda x: "_".join(sorted([x["playerName"], x["Reciever"]])), axis=1)
        lines_df = team_df_pass.groupby(["pair_key"]).x.count().reset_index()
        lines_df.rename({"x": "pass_count"}, axis="columns", inplace=True)
        lines_df = lines_df[lines_df["pass_count"] > 2]

        pitch.scatter(scatter_df.x, scatter_df.y, s=scatter_df.marker_size, color="#FBC806",
                      edgecolors="grey", linewidth=1, alpha=1, ax=ax, zorder=3)

        for _, row in scatter_df.iterrows():
            pitch.annotate(row.playerName, xy=(row.x, row.y), c="black",
                           va="center", ha="center", weight="bold", size=16, ax=ax, zorder=4)

        for _, row in lines_df.iterrows():
            p1, p2 = row["pair_key"].split("_")
            p1x, p1y = scatter_df.loc[scatter_df["playerName"] == p1, ["x", "y"]].iloc[0]
            p2x, p2y = scatter_df.loc[scatter_df["playerName"] == p2, ["x", "y"]].iloc[0]
            lw = row["pass_count"] / lines_df["pass_count"].max() * 10
            pitch.lines(p1x, p1y, p2x, p2y, alpha=1, lw=lw, zorder=2, color="#FBC806", ax=ax)

        ax.set_title(f"{match_name}", fontsize=25, weight="heavy", color="white")

    axs["title"].text(0.5, 0.65, f"{team} Passing Network in {comp}", fontsize=60,
                       va="center", ha="center", color="white", weight="heavy")
    axs["title"].text(0.9, 0.65, "Twitter : Poetic scales", fontsize=40,
                       va="center", ha="center", color="white", weight="heavy")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{team} Passing Network.pdf")
    with PdfPages(out_path) as my_pdf:
        my_pdf.savefig(fig)

    return out_path
