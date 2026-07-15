import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Radar Behaviour Monitoring",
    layout="wide"
)

st.title("🏠 Radar Behaviour Monitoring Dashboard")

# -------------------------------------------------
# Load Data
# -------------------------------------------------

REPORT_PATH = "radar_full_evaluation_report.csv"

if not os.path.exists(REPORT_PATH):
    st.error("CSV report file not found.")
    st.stop()

df = pd.read_csv(REPORT_PATH)

# -------------------------------------------------
# Top Dashboard Metrics
# -------------------------------------------------

total_events = len(df)

fall_count = len(df[df["anomaly_type"] == "impact_fall"])

distress_count = len(
    df[df["anomaly_type"] == "distress_without_recovery"]
)

if fall_count == 0:
    severity = "LOW"
elif fall_count <= 2:
    severity = "MODERATE"
elif fall_count <= 5:
    severity = "HIGH"
else:
    severity = "CRITICAL"

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Events", total_events)
col2.metric("Fall Events", fall_count)
col3.metric("Distress Signals", distress_count)
col4.metric("Severity Level", severity)

st.divider()

# -------------------------------------------------
# Dashboard Tabs
# -------------------------------------------------

tabs = st.tabs([
    "📊 Model Performance",
    "📈 Behaviour Analytics",
    "🕒 Event Timeline",
    "🔥 Fall Heatmap",
    "📑 Reports",
    "🚨 Alerts"
])

# -------------------------------------------------
# TAB 1 : Model Performance
# -------------------------------------------------

with tabs[0]:

    st.header("Model Performance")

    accuracy = (df["true_label"] == df["predicted_label"]).mean()

    st.metric("Model Accuracy", f"{accuracy:.2f}")

    st.subheader("Confusion Matrix")

    cm = pd.crosstab(
        df["true_label"],
        df["predicted_label"]
    )

    fig, ax = plt.subplots(figsize=(8,6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    st.pyplot(fig)

# -------------------------------------------------
# TAB 2 : Behaviour Analytics
# -------------------------------------------------

with tabs[1]:

    st.header("Behaviour Analytics")

    colA, colB = st.columns(2)

    # Anomaly distribution
    with colA:

        st.subheader("Anomaly Event Distribution")

        anomaly_counts = df["anomaly_type"].value_counts()

        fig, ax = plt.subplots()

        ax.bar(
            anomaly_counts.index,
            anomaly_counts.values
        )

        ax.set_ylabel("Count")
        plt.xticks(rotation=30)

        st.pyplot(fig)

    # Activity distribution
    with colB:

        st.subheader("Activity Distribution")

        activity_counts = df["predicted_label"].value_counts()

        fig, ax = plt.subplots()

        ax.pie(
            activity_counts.values,
            labels=activity_counts.index,
            autopct='%1.1f%%'
        )

        ax.set_title("Activity Distribution")

        st.pyplot(fig)

# -------------------------------------------------
# TAB 3 : Behaviour Timeline
# -------------------------------------------------

with tabs[2]:

    st.header("Behaviour Timeline")

    df["timestamp"] = range(len(df))

    fig, ax = plt.subplots(figsize=(12,4))

    fall_mask = df["anomaly_type"].isin(
        ["impact_fall","distress_without_recovery"]
    )

    ax.scatter(
        df["timestamp"][~fall_mask],
        df["predicted_label"][~fall_mask],
        label="Normal Activity",
        s=40
    )

    ax.scatter(
        df["timestamp"][fall_mask],
        df["predicted_label"][fall_mask],
        color="red",
        label="Fall / Distress",
        marker="*",
        s=120
    )

    ax.set_xlabel("Time Step")
    ax.set_ylabel("Activity")

    ax.legend()

    st.pyplot(fig)

# -------------------------------------------------
# TAB 4 : Fall Heatmap
# -------------------------------------------------

with tabs[3]:

    st.header("Fall Event Heatmap")

    fall_events = df[
        df["anomaly_type"].isin(
            ["impact_fall","distress_without_recovery"]
        )
    ]

    timestamps = np.arange(len(fall_events))

    heat, bins = np.histogram(
        timestamps,
        bins=20
    )

    fig, ax = plt.subplots(figsize=(12,3))

    ax.imshow(
        heat.reshape(1,-1),
        cmap="Reds",
        aspect="auto"
    )

    ax.set_yticks([])

    ax.set_title("Fall Event Density")

    st.pyplot(fig)

# -------------------------------------------------
# TAB 5 : Reports
# -------------------------------------------------

with tabs[4]:

    st.header("Radar Behaviour Reports")

    report_option = st.radio(
        "Select Report Type",
        ["Last X Minutes Report", "Custom Time Range Report"]
    )

    # -------------------------------------------------
    # Prepare dataframe with timestamps (seconds)
    # -------------------------------------------------

    seconds_per_frame = 5
    df_plot = df.copy()
    df_plot["timestamp"] = np.arange(len(df_plot)) * seconds_per_frame

    max_time = int(df_plot["timestamp"].max())

    # -------------------------------------------------
    # OPTION 1 : Last X Minutes Report
    # -------------------------------------------------

    if report_option == "Last X Minutes Report":

        st.subheader("Report for Last X Minutes")

        minutes = st.slider(
            "Select observation window (minutes)",
            1,
            30,
            10
        )

        samples_per_minute = int(60 / seconds_per_frame)

        window_df = df_plot.tail(minutes * samples_per_minute)

        fall_count = len(
            window_df[window_df["anomaly_type"] == "impact_fall"]
        )

        distress_count = len(
            window_df[window_df["anomaly_type"] == "distress_without_recovery"]
        )

        st.write("Events in window:", len(window_df))
        st.write("Falls detected:", fall_count)
        st.write("Distress signals:", distress_count)

        # ---- Timeline Plot ----

        st.subheader("Behaviour Timeline")

        fig, ax = plt.subplots(figsize=(12,4))

        fall_mask = window_df["anomaly_type"].isin(
            ["impact_fall","distress_without_recovery"]
        )

        ax.scatter(
            window_df["timestamp"][~fall_mask],
            window_df["predicted_label"][~fall_mask],
            label="Normal",
            s=40
        )

        ax.scatter(
            window_df["timestamp"][fall_mask],
            window_df["predicted_label"][fall_mask],
            color="red",
            marker="*",
            label="Fall / Distress",
            s=120
        )

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Activity")

        ax.legend()

        st.pyplot(fig)

        # ---- Text Report ----

        st.subheader("Generated Behaviour Report")

        report = f"""
RADAR BEHAVIOUR REPORT

Observation Window: Last {minutes} minutes

Total Events: {len(window_df)}

Fall Events: {fall_count}

Distress Signals: {distress_count}
"""

        st.code(report)

    # -------------------------------------------------
    # OPTION 2 : Custom Time Range Report
    # -------------------------------------------------

    else:

        st.subheader("Custom Time Range Behaviour Report")

        start_time = st.number_input(
            "Start Time (seconds)",
            0,
            max_time,
            0
        )

        end_time = st.number_input(
            "End Time (seconds)",
            0,
            max_time,
            max_time
        )

        range_df = df_plot[
            (df_plot["timestamp"] >= start_time) &
            (df_plot["timestamp"] <= end_time)
        ]

        fall_count = len(
            range_df[range_df["anomaly_type"] == "impact_fall"]
        )

        distress_count = len(
            range_df[range_df["anomaly_type"] == "distress_without_recovery"]
        )

        st.write("Events in selected range:", len(range_df))
        st.write("Falls detected:", fall_count)
        st.write("Distress signals:", distress_count)

        # ---- Timeline Plot with highlighted range ----

        st.subheader("Behaviour Timeline with Selected Range")

        fig, ax = plt.subplots(figsize=(12,4))

        fall_mask = df_plot["anomaly_type"].isin(
            ["impact_fall","distress_without_recovery"]
        )

        ax.scatter(
            df_plot["timestamp"][~fall_mask],
            df_plot["predicted_label"][~fall_mask],
            label="Normal",
            s=30
        )

        ax.scatter(
            df_plot["timestamp"][fall_mask],
            df_plot["predicted_label"][fall_mask],
            color="red",
            marker="*",
            label="Fall / Distress",
            s=100
        )

        # highlight selected range
        ax.axvspan(
            start_time,
            end_time,
            color="yellow",
            alpha=0.3,
            label="Selected Range"
        )

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Activity")

        ax.legend()

        st.pyplot(fig)

        # ---- Text Report ----

        st.subheader("Generated Behaviour Report")

        report = f"""
RADAR BEHAVIOUR REPORT

Observation Range: {start_time} – {end_time} seconds

Total Events: {len(range_df)}

Fall Events: {fall_count}

Distress Signals: {distress_count}
"""

        st.code(report)