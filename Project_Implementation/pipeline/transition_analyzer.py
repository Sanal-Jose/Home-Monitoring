import pandas as pd


def build_transition_matrix(df):

    labels = df["predicted_label"].tolist()

    transitions = []

    for i in range(len(labels) - 1):

        transitions.append(
            (labels[i], labels[i + 1])
        )

    transition_df = pd.DataFrame(
        transitions,
        columns=["from_activity", "to_activity"]
    )

    transition_matrix = pd.crosstab(
        transition_df["from_activity"],
        transition_df["to_activity"],
        normalize="index"
    )

    return transition_matrix

def detect_transition_anomalies(df, threshold=0.05):

    matrix = build_transition_matrix(df)

    labels = df["predicted_label"].tolist()

    anomalies = []

    for i in range(len(labels) - 1):

        a = labels[i]
        b = labels[i + 1]

        prob = matrix.loc[a, b] if b in matrix.columns else 0

        if prob < threshold:

            anomalies.append({
                "index": i,
                "from": a,
                "to": b,
                "probability": prob
            })

    return anomalies