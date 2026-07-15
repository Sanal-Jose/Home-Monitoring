from pipeline.transition_analyzer import detect_transition_anomalies

class RiskEngine:

    def evaluate(self, event, memory, df):

        risk = 0

        # Detect unusual activity transitions
        transition_anomalies = detect_transition_anomalies(df)

        if len(transition_anomalies) > 3:
            risk += 5

        # Direct anomaly risk
        if event["anomaly_type"] == "impact_fall":
            risk += 10

        if event["anomaly_type"] == "distress_without_recovery":
            risk += 7

        # Behaviour memory influence
        recent_falls = memory.get_fall_count()

        risk += recent_falls * 2

        # Risk level classification
        if risk >= 15:
            level = "CRITICAL"
        elif risk >= 8:
            level = "HIGH"
        else:
            level = "LOW"

        return {
            "risk_score": risk,
            "risk_level": level
        }