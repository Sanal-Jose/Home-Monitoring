import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from pipeline.timeline import generate_timestamps
from pipeline.transition_analyzer import build_transition_matrix
from pipeline.report_engine import generate_report
from pipeline.monitoring_agent import MonitoringAgent


# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Radar Behaviour Monitoring",
    layout="wide"
)

st.title("🏠 Radar Behaviour Monitoring Dashboard")


# -------------------------------------------------
# Configuration
# -------------------------------------------------

REPORT_PATH = "radar_full_evaluation_report.csv"
SECONDS_PER_FRAME = 5


# -------------------------------------------------
# Load Data
# -------------------------------------------------

if not os.path.exists(REPORT_PATH):
    st.error("CSV report file not found.")
    st.stop()

df = pd.read_csv(REPORT_PATH)

# apply shared timeline logic
df = generate_timestamps(df, seconds_per_frame=SECONDS_PER_FRAME)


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
# Tabs
# -------------------------------------------------

tabs = st.tabs([
    "📊 Model Performance",
    "📈 Behaviour Analytics",
    "🕒 Event Timeline",
    "🔥 Fall Heatmap",
    "📑 Reports",
    "🚨 Alerts",
    "🔄 Transition Analysis",
    "📉 Risk Monitoring"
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

    ax.set_xlabel("Time (seconds)")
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

    timestamps = fall_events["timestamp"]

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

    max_time = int(df["timestamp"].max())

    # -------------------------
    # LAST X MINUTES REPORT
    # -------------------------

    if report_option == "Last X Minutes Report":

        minutes = st.slider(
            "Select observation window (minutes)",
            1,
            30,
            10
        )

        samples_per_minute = int(60 / SECONDS_PER_FRAME)

        window_df = df.tail(minutes * samples_per_minute)

        report = generate_report(window_df)

        st.write("Events in window:", report["total_transitions"])
        st.write("Falls detected:", report["fall_count"])
        st.write("Distress signals:", report["distress_count"])

        st.subheader("Generated Behaviour Report")

        report_text = f"""
RADAR BEHAVIOUR REPORT

Observation Window: Last {minutes} minutes

Total Behaviour Transitions: {report["total_transitions"]}

Detected {report["fall_count"]} fall event(s)
Detected {report["distress_count"]} distress signal(s)

Severity Level: {report["severity"]}
"""

        st.code(report_text)

    # -------------------------
    # CUSTOM RANGE REPORT
    # -------------------------

    else:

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

        range_df = df[
            (df["timestamp"] >= start_time) &
            (df["timestamp"] <= end_time)
        ]

        report = generate_report(range_df)

        st.write("Events in selected range:", report["total_transitions"])
        st.write("Falls detected:", report["fall_count"])
        st.write("Distress signals:", report["distress_count"])

        st.subheader("Generated Behaviour Report")

        report_text = f"""
RADAR BEHAVIOUR REPORT

Observation Range: {start_time} – {end_time} seconds

Total Behaviour Transitions: {report["total_transitions"]}

Detected {report["fall_count"]} fall event(s)
Detected {report["distress_count"]} distress signal(s)

Severity Level: {report["severity"]}
"""

        st.code(report_text)


# -------------------------------------------------
# TAB 6 : Alerts
# -------------------------------------------------

with tabs[5]:

    st.header("Alerts")

    alerts = df[
        df["anomaly_type"].isin(
            ["impact_fall","distress_without_recovery"]
        )
    ]

    if len(alerts) == 0:

        st.success("No alerts detected")

    else:

        st.error(f"{len(alerts)} critical events detected")

        st.dataframe(
            alerts[[
                "timestamp",
                "predicted_label",
                "anomaly_type"
            ]]
        )


# -------------------------------------------------
# TAB 7 : Transition Analysis
# -------------------------------------------------

with tabs[6]:

    st.header("Activity Transition Matrix")

    matrix = build_transition_matrix(df)

    fig, ax = plt.subplots(figsize=(8,6))

    sns.heatmap(
        matrix,
        cmap="viridis",
        annot=True,
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Activity Transition Probability")

    st.pyplot(fig)


# -------------------------------------------------
# TAB 8 : Risk Monitoring
# -------------------------------------------------

with tabs[7]:

    st.header("Agentic Risk Monitoring")

    agent = MonitoringAgent()

    risk_scores = []

    for _, row in df.iterrows():

        event = {
            "predicted_label": row["predicted_label"],
            "anomaly_type": row["anomaly_type"]
        }

        result = agent.process_event(event, df)

        risk_scores.append(result["risk"]["risk_score"])

    df["risk_score"] = risk_scores

    fig, ax = plt.subplots(figsize=(12,4))

    ax.plot(
        df["timestamp"],
        df["risk_score"]
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Risk Score")

    ax.set_title("Risk Escalation Over Time")

    st.pyplot(fig)