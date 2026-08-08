"""
Central configuration for the Scoresway event-data pipeline.

Every hardcoded path / "magic" value that used to live scattered across the
notebook cells (os.chdir(...) calls, file names, the team/competition under
analysis, plotting colours, etc.) lives here so the rest of the codebase
never hardcodes a path again. Edit this file per-run instead of editing code.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Data locations
# ---------------------------------------------------------------------------

# Folder containing one Excel file per match, exported from Scoresway.
# (was: os.chdir(r'D:\Leagues Data\League data\Scoresway\FIFA_World_Cup'))
RAW_MATCH_DATA_DIR = Path(r"D:\Leagues Data\League data\Scoresway\2025_26_Season\La_Liga_scoresway_2025_26")

# CSV holding the Opta-style 12x16(ish) xT grid.
# (was: os.chdir(r'D:\Notebooks\Analysis\Opta'); pd.read_csv('xT_Grid.csv'))
XT_GRID_PATH = Path(r"D:\Notebooks\Analysis\Opta\xT_Grid.csv")

# Where team/player aggregate CSVs get written.
# (was: os.chdir(r'D:\Notebooks\Analysis\Analysis Pipeline'))
ANALYSIS_PIPELINE_DIR = Path(r"D:\Notebooks\Analysis\Analysis Pipeline\League_Table_event_data")

# Where per-team PDF visuals get written/merged.
# (was: os.chdir(r'D:\Notebooks\Analysis\Analysis Pipeline\Tournament_analysis'))
TOURNAMENT_OUTPUT_DIR = ANALYSIS_PIPELINE_DIR / "Tournament_analysis"

# ---------------------------------------------------------------------------
# Event-type cleanup
# ---------------------------------------------------------------------------

# Administrative event types dropped right after load.
EXCLUDED_TYPES_ON_LOAD = [
    "Team set up ", "Start ", "Deleted event ",
    "Formation change ", "Collection End ", "Condition change ",
]

# Non-analytical event types dropped after the first cleanup pass.
EXCLUDED_TYPES_POST_CLEAN = [
    "Start delay", "End delay", "End", "Foul", "Card", "Foul throw-in",
    "Out", "Corner Awarded", "Official change",
]

# Renaming applied to a handful of event type labels coming out of Scoresway.
EVENT_TYPE_RENAME = {
    "Ball recovery": "BallRecovery",
    "Take On": "TakeOn",
    "Ball touch": "BallTouch",
    "Player off": "SubstitutionOff",
    "Player on": "SubstitutionOn",
}

# Event types counted per player/team in the aggregation stage.
PLAYER_EVENT_TYPES = [
    "Pass", "Interception", "Clearance", "Aerial", "BallTouch", "BallRecovery",
    "Tackle", "TakeOn", "Goal", "Challenge",
]

# ---------------------------------------------------------------------------
# Carry-detection thresholds
# ---------------------------------------------------------------------------

CARRY_DEAD_BALL_EVENTS = ["Corner Awarded", "Foul throw-in", "Start delay", "End delay"]
CARRY_NON_CARRY_EVENTS = ["Pass", "Goal", "Miss", "Attempt Saved", "Post"]
CARRY_MIN_DISTANCE = 3       # metres (Opta 0-100 scale units)
CARRY_MAX_TIME_DIFF = 8      # seconds
PROGRESSIVE_CARRY_DX_THRESHOLD = 10

# ---------------------------------------------------------------------------
# Possession-break / SCA-GCA logic
# ---------------------------------------------------------------------------

POSSESSION_BREAK_DEFENSIVE_EVENTS = [
    "Interception", "Tackle", "Clearance", "BallRecovery", "Aerial", "Challenge",
]
POSSESSION_BREAK_OTHER_EVENTS = ["Foul", "Out", "Offside Pass"]
SHOT_EVENT_TYPES = ["Miss", "Attempt Saved", "Goal", "Post"]
SCA_ACTION_FOUL_TYPES = ["Foul Won", "Foul"]
SCA_GCA_LOOKBACK_ACTIONS = 2  # number of preceding actions credited per shot/goal

# ---------------------------------------------------------------------------
# Team-level visuals
# ---------------------------------------------------------------------------

# # Default team & competition label used by the single-team plotting section.
# TEAM = "Manchester City FC"
# COMPETITION_LABEL = "EPL 2025-26"
#
WATERMARK_TEXT = "Made by\nTwitter @Nack134\nInstagram @poetic_scales\nYoutube @Poetic Scales"
#
# METRICS_FOR_COMPARISON = [
#     "PPDA", "Field_tilt_%", "Assisted_Shots", "Rapid_Plays", "High_Turnovers",
#     "Buildup_Play_Sequence", "Shot_Ending_Passing_Sequence",
#     "Goal_Ending_Passing_Sequence", "Defensive_action_lead_to_counter",
# ]

# ---------------------------------------------------------------------------
# Possession Chain Breakdown
# ---------------------------------------------------------------------------

# A possession with ≤ this many touches AND high xT/touch = Counter Attack.
COUNTER_MAX_TOUCHES = 6

# Minimum xT-per-touch for a short possession to be labelled a counter.
# Set relative to your xT grid scale (Opta 12×16 grid max single-pass xT ≈ 0.10).
COUNTER_MIN_XT_PER_TOUCH = 0.01

# A possession with ≥ this many touches AND low xT/touch = Sustained Buildup.
BUILDUP_MIN_TOUCHES = 10

# Maximum xT-per-touch for a long possession to be labelled sustained buildup.
BUILDUP_MAX_XT_PER_TOUCH = 0.005

# Event types that mark a possession as a "finishing" chain (shot / goal).
POSSESSION_CHAIN_FINISHING_TYPES = ["Miss", "Attempt Saved", "Goal", "Post"]

# ---------------------------------------------------------------------------
# Rolling PPDA (15-minute windows)
# ---------------------------------------------------------------------------

# Width of each time window in minutes.
PPDA_WINDOW_MINUTES = 15

# x-coordinate threshold: only events with x > this value are included in
# the PPDA calculation (opponent in their own defensive half).
PPDA_WINDOW_X_THRESHOLD = 40   # consistent with the match-level PPDA threshold

# ---------------------------------------------------------------------------
# Low Block Index
# ---------------------------------------------------------------------------

# Defensive action types used to compute average defensive position.
LOW_BLOCK_DEF_ACTION_TYPES = [
    "Tackle", "Interception", "Challenge", "BallRecovery", "Clearance", "Aerial",
]

# If True, only count *successful* defensive actions (cleaner signal).
LOW_BLOCK_SUCCESSFUL_ONLY = False
