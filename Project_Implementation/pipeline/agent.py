class HomeCareAgent:

    def __init__(self):
        self.state = {}

    def reason(self, semantics):

        anomaly = semantics["anomaly_type"]

        if anomaly == "impact_fall":

            return {
                "risk_score": 10,
                "alert": True,
                "reason": "Fall detected"
            }

        if anomaly == "distress_without_recovery":

            return {
                "risk_score": 8,
                "alert": True,
                "reason": "Distress gesture detected"
            }

        return {
            "risk_score": 1,
            "alert": False,
            "reason": "Normal behaviour"
        }