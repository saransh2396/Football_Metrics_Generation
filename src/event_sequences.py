"""
Per-game event-sequence flags computed match by match:
- Assisted_Shots: a shot immediately preceded by a pass
- Rapid_Plays: a pass that leads to a shot within the next 5 actions
- Defensive_action_lead_to_counter (+ which team finished the counter,
  + which defensive third it started from)
- Pressing / gegenpress event flags (pressures, losses, regains, press-recoveries,
  time-to-first-pressure, regain -> shot, territory gained, high-turnover conversion)
"""

import numpy as np
import pandas as pd

DEFENSIVE_ACTION_TYPES = ["Tackle", "Interception", "Challenge", "BallRecovery"]
COUNTER_WINDOW_SECONDS = 15
COUNTER_FINISHING_TYPES = ["Miss", "Attempt Saved", "Goal", "ShotOnPost", "Post", "Corner Awarded"]

# ── Pressing / gegenpress settings ──────────────────────────────────────
# The data has no "pressure" event, so a recorded pressure = a defensive action on the ball carrier.
PRESSURE_TYPES = ["Tackle", "Challenge", "Interception"]
TAKE_ON_TYPES = ["TakeOn", "Take On"]          # parquet vs raw naming
FINAL_THIRD_X = 66.7                            # x is always measured from the team's own goal (0) to the opponent's (100)
PRESS_RECOVERY_MIN_X = 50                       # regain must happen in the opponent's half
PRESS_RECOVERY_SECONDS = 5                      # regain within 5s of losing the ball
T1P_MAX_SECONDS = 15                            # stop looking for a first pressure after this
TERRITORY_WINDOW_SECONDS = 10
REGAIN_SHOT_WINDOW_SECONDS = 15
HT_CONVERSION_WINDOW_SECONDS = 15
OWN_GOAL_X_MAX = 30                             # own goals are logged under the scorer's team, deep in own half
PITCH_LENGTH_M = 105                            # x (0-100) -> meters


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


def _flag_pressing_metrics(final_df_game):
    """Event-level pressing flags for one game (must already be sorted by Total_seconds, index 0..n-1).

    New columns
      Pressure_Event, Pressure_in_Opp_Final_Third   : recorded pressures (Tackle / Challenge / Interception)
      Possession_Loss                                : unsuccessful pass, Dispossessed, failed take-on
      Time_to_First_Pressure                         : on a loss row, seconds until a teammate's first pressure (NaN if none)
      Regain_Event                                   : BallRecovery, Interception, successful Tackle
      Press_Recovery                                 : regain in opp half within 5s of that team's last loss, no possession in between
      Loss_Recovered_5s_Opp_Half                     : on the loss row that was recovered that way
      Regain_First_Pass_Length / _Forward_m          : on a Press_Recovery row, first pass after it (meters)
      Territory_Gain_10s                             : on a Regain row, metres gained by the team over the next 10s
      Regain_To_Shot_Seconds                         : on an opp-half Regain row, seconds to that team's next shot
      HT_Led_To_Shot / HT_Led_To_Goal                : on a high_turnovers row, team shoots / scores within 15s
    """
    g = final_df_game
    n = len(g)
    t = g["Total_seconds"].to_numpy(dtype=float)
    period = g["periodId"].to_numpy()
    team = g["team"].to_numpy()
    typ = g["type"].to_numpy()
    ok = (g["outcomeType"] == "Successful").to_numpy()
    x = g["x"].to_numpy(dtype=float)
    end_x = g["endX"].fillna(0).to_numpy(dtype=float)
    pass_len = g["pass_length"].to_numpy(dtype=float)

    is_pass = typ == "Pass"
    is_goal = (typ == "Goal") & (x >= OWN_GOAL_X_MAX)
    is_shot = g["is_shot"].fillna(False).to_numpy(dtype=bool) & ~((typ == "Goal") & (x < OWN_GOAL_X_MAX))

    is_pressure = np.isin(typ, PRESSURE_TYPES)
    is_loss = (is_pass & ~ok) | (typ == "Dispossessed") | (np.isin(typ, TAKE_ON_TYPES) & ~ok)
    has_ball = is_pass & ok
    is_regain = (typ == "BallRecovery") | (typ == "Interception") | ((typ == "Tackle") & ok)
    got_ball = has_ball | is_regain            # an event that shows its team is in possession

    def window(i, seconds):
        return range(i + 1, np.searchsorted(t, t[i] + seconds, side="right"))

    # ---- Time to first pressure (per loss) ----
    t1p = np.full(n, np.nan)
    for i in np.flatnonzero(is_loss):
        for j in window(i, T1P_MAX_SECONDS):
            if period[j] != period[i]:
                break
            if team[j] == team[i]:
                if is_pressure[j]:
                    t1p[i] = t[j] - t[i]
                    break
                if got_ball[j]:          # won it back / kept it with no pressure event
                    break

    # ---- Press-recoveries: regain in opp half within 5s of the team's last loss ----
    press_rec = np.zeros(n, dtype=bool)
    loss_recovered = np.zeros(n, dtype=bool)
    last_loss = {}
    for i in range(n):
        tm = team[i]
        li = last_loss.get(tm)
        if is_regain[i]:
            if (li is not None and period[li] == period[i]
                    and t[i] - t[li] <= PRESS_RECOVERY_SECONDS and x[i] > PRESS_RECOVERY_MIN_X):
                press_rec[i] = True
                loss_recovered[li] = True
            last_loss[tm] = None
        elif is_loss[i]:
            last_loss[tm] = i
        elif has_ball[i]:
            last_loss[tm] = None

    # ---- First pass after a press-recovery ----
    first_len = np.full(n, np.nan)
    first_fwd = np.full(n, np.nan)
    for i in np.flatnonzero(press_rec):
        for j in window(i, PRESS_RECOVERY_SECONDS):
            if period[j] != period[i]:
                break
            if team[j] == team[i]:
                if is_pass[j]:
                    first_len[i] = pass_len[j]
                    first_fwd[i] = (end_x[j] - x[j]) * PITCH_LENGTH_M / 100
                    break
            elif got_ball[j]:
                break

    # ---- Territory gained after a regain (best x reached by the team in the next 10s) ----
    terr = np.full(n, np.nan)
    for i in np.flatnonzero(is_regain):
        best = x[i]
        for j in window(i, TERRITORY_WINDOW_SECONDS):
            if period[j] != period[i]:
                break
            if team[j] == team[i]:
                if is_loss[j]:
                    break
                best = max(best, x[j])
                if has_ball[j]:
                    best = max(best, end_x[j])
            elif got_ball[j]:
                break
        terr[i] = (best - x[i]) * PITCH_LENGTH_M / 100

    # ---- Regain (opp half) -> shot ----
    regain_to_shot = np.full(n, np.nan)
    for i in np.flatnonzero(is_regain & (x > PRESS_RECOVERY_MIN_X)):
        for j in window(i, REGAIN_SHOT_WINDOW_SECONDS):
            if period[j] != period[i]:
                break
            if team[j] == team[i]:
                if is_shot[j]:
                    regain_to_shot[i] = t[j] - t[i]
                    break
                if is_loss[j]:
                    break
            elif got_ball[j]:
                break

    g["Pressure_Event"] = is_pressure
    g["Pressure_in_Opp_Final_Third"] = is_pressure & (x > FINAL_THIRD_X)
    g["Possession_Loss"] = is_loss
    g["Time_to_First_Pressure"] = t1p
    g["Regain_Event"] = is_regain
    g["Press_Recovery"] = press_rec
    g["Loss_Recovered_5s_Opp_Half"] = loss_recovered
    g["Regain_First_Pass_Length"] = first_len
    g["Regain_First_Pass_Forward_m"] = first_fwd
    g["Territory_Gain_10s"] = terr
    g["Regain_To_Shot_Seconds"] = regain_to_shot

    # ---- High-turnover conversion (needs the existing high_turnovers flag) ----
    if "high_turnovers" in g.columns:
        ht_shot = np.zeros(n, dtype=bool)
        ht_goal = np.zeros(n, dtype=bool)
        for i in np.flatnonzero(g["high_turnovers"].fillna(False).to_numpy(dtype=bool)):
            for j in window(i, HT_CONVERSION_WINDOW_SECONDS):
                if period[j] != period[i]:
                    break
                if team[j] == team[i]:
                    ht_shot[i] |= is_shot[j]
                    ht_goal[i] |= is_goal[j]
        g["HT_Led_To_Shot"] = ht_shot
        g["HT_Led_To_Goal"] = ht_goal

    return g


def add_assisted_shots_rapid_plays_and_counters(final_df, gameid):
    """Run the per-game sequence flagging above for every game_id and recombine (cell 17)."""
    final_final_df = pd.DataFrame()

    for game_id in gameid:
        final_df_game = final_df[final_df["game_id"] == game_id].reset_index(drop=True)
        final_df_game["Total_seconds"] = final_df_game["minute"] * 60 + final_df_game["second"]
        final_df_game = final_df_game.sort_values(by="Total_seconds", ascending=True).reset_index(drop=True)

        final_df_game = _flag_assisted_shots_and_rapid_plays(final_df_game)
        final_df_game = _flag_defensive_action_counters(final_df_game)
        final_df_game = _flag_pressing_metrics(final_df_game)

        final_final_df = pd.concat([final_final_df, final_df_game], axis=0, ignore_index=True)

    return final_final_df
