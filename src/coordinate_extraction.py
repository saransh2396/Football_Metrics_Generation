"""
Helpers for pulling fields out of Opta/Scoresway's stringified 'qualifier'
column (a Python-literal list of {'qualifierName': ..., 'value': ...} dicts).
"""

import ast


def extract_pass_coordinates(qualifier):
    """Return (pass_end_x, pass_end_y, pass_length) parsed out of a pass event's qualifier string."""
    try:
        qualifiers = ast.literal_eval(qualifier)
        pass_end_x = next((item["value"] for item in qualifiers if item["qualifierName"] == "Pass End X"), None)
        pass_end_y = next((item["value"] for item in qualifiers if item["qualifierName"] == "Pass End Y"), None)
        pass_length = next((item["value"] for item in qualifiers if item["qualifierName"] == "Length"), None)
        return pass_end_x, pass_end_y, pass_length
    except (ValueError, SyntaxError):
        return None, None, None


def extract_shot_coordinates(qualifier):
    """Return (goal_mouth_y, goal_mouth_z) parsed out of a shot event's qualifier string."""
    try:
        qualifiers = ast.literal_eval(qualifier)
        goal_mouth_y = next((item["value"] for item in qualifiers if item["qualifierName"] == "Goal mouth y co-ordinate"), None)
        goal_mouth_z = next((item["value"] for item in qualifiers if item["qualifierName"] == "Goal mouth z co-ordinate"), None)
        return goal_mouth_y, goal_mouth_z
    except (ValueError, SyntaxError):
        return None, None
