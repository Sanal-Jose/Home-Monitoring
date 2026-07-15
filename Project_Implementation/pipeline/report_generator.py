def generate_text(agent_output, semantics):

    anomaly = semantics["anomaly_type"]

    if anomaly == "impact_fall":

        return "A fall event has been detected."

    if anomaly == "distress_without_recovery":

        return "The subject appears to be requesting help."

    return "Normal activity observed."