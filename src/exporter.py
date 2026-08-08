"""Write the final team/player aggregate dataframes to CSV."""

import os

def export_final_event_data(after_passing_sequence_df, comp, output_dir):
    """Save after_passing_sequence_df as Events_<comp>.parquet into output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    events_path = os.path.join(output_dir, f"Events_{comp}.parquet")

    after_passing_sequence_df.to_parquet(events_path, index=False)

    return events_path



def export_team_player_data(teams_new_data_df, players_new_data_df, comp, output_dir):
    """Save Teams_data_<comp>.csv and Players_data_<comp>.csv into output_dir (cell 72)."""
    os.makedirs(output_dir, exist_ok=True)
    teams_path = os.path.join(output_dir, f"Teams_data_{comp}.csv")
    players_path = os.path.join(output_dir, f"Players_data_{comp}.csv")

    teams_new_data_df.to_csv(teams_path)
    players_new_data_df.to_csv(players_path)

    return teams_path, players_path
