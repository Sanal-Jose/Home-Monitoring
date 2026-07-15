import numpy as np


def generate_timestamps(df, seconds_per_frame=5):

    df = df.copy()

    df["timestamp"] = np.arange(len(df)) * seconds_per_frame

    return df