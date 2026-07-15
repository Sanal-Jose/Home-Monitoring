import pandas as pd


def compute_transitions(df):

    transitions = []

    labels = df["predicted_label"].tolist()

    for i in range(len(labels)-1):

        transitions.append(
            (labels[i], labels[i+1])
        )

    transition_df = pd.DataFrame(
        transitions,
        columns=["from","to"]
    )

    return transition_df.value_counts().reset_index(name="count")