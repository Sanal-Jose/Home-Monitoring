def generate_alert(event, risk):

    if risk["risk_level"] == "CRITICAL":

        return {
            "alert": True,
            "message": "Immediate assistance required!"
        }

    if risk["risk_level"] == "HIGH":

        return {
            "alert": True,
            "message": "Potential dangerous behaviour detected."
        }

    return {
        "alert": False,
        "message": "No alert"
    }