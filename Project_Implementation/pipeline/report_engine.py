import pandas as pd


def generate_report(df, start_time=None, end_time=None):

    df = df.copy()

    # Apply time filtering
    if start_time is not None and end_time is not None:
        df = df[
            (df["timestamp"] >= start_time) &
            (df["timestamp"] <= end_time)
        ]

    total_transitions = len(df)

    activity_distribution = df["predicted_label"].value_counts().to_dict()

    fall_events = df[df["anomaly_type"] == "impact_fall"]

    distress_events = df[df["anomaly_type"] == "distress_without_recovery"]

    fall_count = len(fall_events)
    distress_count = len(distress_events)

    # Severity logic
    if fall_count == 0:
        severity = "LOW"
    elif fall_count <= 2:
        severity = "MODERATE"
    elif fall_count <= 5:
        severity = "HIGH"
    else:
        severity = "CRITICAL"

    return {
        "total_transitions": total_transitions,
        "activity_distribution": activity_distribution,
        "fall_count": fall_count,
        "distress_count": distress_count,
        "severity": severity
    }