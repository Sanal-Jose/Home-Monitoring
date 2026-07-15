def semantic_mapper(activity_label, confidence=1.0):

    if activity_label == "Walking to falling":
        anomaly = "impact_fall"

    elif activity_label == "Falling to waving for help":
        anomaly = "distress_without_recovery"

    else:
        anomaly = "normal_activity"

    return {
        "activity": activity_label,
        "anomaly_type": anomaly,
        "confidence": confidence
    }