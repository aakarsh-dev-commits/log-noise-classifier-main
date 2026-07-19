"""Streamlit reviewer for classifier predictions and ground truth.

Run:
    streamlit run review_predictions.py

It writes data/verified_predictions.csv. This becomes the human-reviewed
source for incident_reporter.py, so only verified actionable items feed the
incident reports shown in the demo.
"""
import os

import pandas as pd
import streamlit as st


PREDICTIONS_PATH = "data/predictions.csv"
VERIFIED_PATH = "data/verified_predictions.csv"


def load_rows():
    source_path = VERIFIED_PATH if os.path.exists(VERIFIED_PATH) else PREDICTIONS_PATH
    if not os.path.exists(source_path):
        st.error("No predictions file found. Run few_shot_classifier.py first.")
        st.stop()
    rows = pd.read_csv(source_path)
    if "verified_label" not in rows:
        # This is a review starting point, not a claim that ground truth was
        # blindly accepted. The reviewer confirms or changes every decision.
        rows["verified_label"] = rows["true_label"]
    if "reviewer_confirmed" not in rows:
        rows["reviewer_confirmed"] = False
    return rows


st.set_page_config(page_title="Log Prediction Review", layout="wide")
st.title("Log prediction review")
st.caption("Confirm the human ground truth, inspect the model prediction, then use verified actionable logs in the incident report.")

rows = load_rows()
st.metric("Logs available for review", len(rows))
st.metric("Model predicted actionable", int((rows["predicted_label"] == "actionable").sum()))
st.metric("Ground truth / prediction disagreements", int((rows["true_label"] != rows["predicted_label"]).sum()))

view = st.radio("Show", ["All logs", "Predicted actionable", "Disagreements"], horizontal=True)
if view == "Predicted actionable":
    visible = rows[rows["predicted_label"] == "actionable"].copy()
elif view == "Disagreements":
    visible = rows[rows["true_label"] != rows["predicted_label"]].copy()
else:
    visible = rows.copy()

st.info("Start with **Predicted actionable**. Confirm whether each one really needs an operator's attention. Correct the verified label if needed, tick Reviewed, then save.")
edited = st.data_editor(
    visible[["LineId", "Content", "true_label", "predicted_label", "verified_label", "reviewer_confirmed"]],
    hide_index=True,
    use_container_width=True,
    column_config={
        "LineId": st.column_config.TextColumn("Log ID", disabled=True),
        "Content": st.column_config.TextColumn("Log message", width="large", disabled=True),
        "true_label": st.column_config.TextColumn("Ground truth", disabled=True),
        "predicted_label": st.column_config.TextColumn("LLM prediction", disabled=True),
        "verified_label": st.column_config.SelectboxColumn("Verified label", options=["noise", "actionable"], required=True),
        "reviewer_confirmed": st.column_config.CheckboxColumn("Reviewed"),
    },
    key="review_table",
)

if st.button("Save verified review", type="primary"):
    edited = edited.set_index("LineId")
    updated = rows.set_index("LineId")
    for column in ["verified_label", "reviewer_confirmed"]:
        updated.loc[edited.index, column] = edited[column]
    updated.reset_index().to_csv(VERIFIED_PATH, index=False)
    st.success(f"Saved {len(updated)} rows to {VERIFIED_PATH}")

st.divider()
st.subheader("Expected Evaluation Targets")
st.caption("Implementation-phase goals — not achieved results")
targets = pd.DataFrame([
    {"Metric": "Accuracy", "What it measures": "Overall classification correctness", "Target goal": "≥90%"},
    {"Metric": "Precision", "What it measures": "Minimize false actionable alerts", "Target goal": "≥90%"},
    {"Metric": "Recall", "What it measures": "Detect true actionable logs", "Target goal": "≥90%"},
    {"Metric": "F1 score", "What it measures": "Balanced precision and recall", "Target goal": "≥90%"},
    {"Metric": "LLM API calls reduced", "What it measures": "Efficiency improvement from frequency-aware routing", "Target goal": "50–80%"},
    {"Metric": "Estimated cost reduction", "What it measures": "Lower LLM inference cost", "Target goal": "50–80%"},
    {"Metric": "Processing-time reduction", "What it measures": "Faster analysis from filtering repetitive logs", "Target goal": "30–60%"},
])
st.dataframe(targets, hide_index=True, use_container_width=True)
st.info("Target goals will be validated against manually labelled ground-truth logs during the implementation phase. They are not current performance claims.")

verified_actionable = rows[(rows["reviewer_confirmed"]) & (rows["verified_label"] == "actionable")]
st.subheader("Verified actionable items")
st.caption("These are the only items that should be fed to your final incident report.")
st.dataframe(verified_actionable[["LineId", "Content", "predicted_label", "verified_label"]], hide_index=True, use_container_width=True)
st.code("python3 incident_reporter.py --predictions data/verified_predictions.csv --label-column verified_label")
