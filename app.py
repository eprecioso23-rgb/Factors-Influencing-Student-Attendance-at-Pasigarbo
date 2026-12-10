import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Pasigarbo Student Attendance Analytics",
    page_icon="🎓",
    layout="wide"
)

DATA_PATH = "data/pasigarbo_sample_dataset.csv"
TARGET = "Attended_Most_Recent_Pasigarbo"

LIKERT_COLUMNS = [
    "Interest_in_Activities_and_Competitions_1_to_5",
    "Awareness_of_Schedule_and_Announcements_1_to_5",
    "Class_Schedule_Allowed_Attendance_1_to_5",
    "Enough_Free_Time_to_Attend_1_to_5",
    "Transportation_and_Distance_Affected_Attendance_1_to_5",
    "Available_Budget_Enough_for_Event_Expenses_1_to_5",
    "Encouragement_from_Friends_or_Classmates_1_to_5",
]

FRIENDLY_NAMES = {
    "Interest_in_Activities_and_Competitions_1_to_5": "Interest in activities",
    "Awareness_of_Schedule_and_Announcements_1_to_5": "Awareness of schedule",
    "Class_Schedule_Allowed_Attendance_1_to_5": "Class schedule suitability",
    "Enough_Free_Time_to_Attend_1_to_5": "Enough free time",
    "Transportation_and_Distance_Affected_Attendance_1_to_5": "Transportation / distance barrier",
    "Available_Budget_Enough_for_Event_Expenses_1_to_5": "Budget sufficiency",
    "Encouragement_from_Friends_or_Classmates_1_to_5": "Peer encouragement",
}

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    for col in LIKERT_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

df = load_data()

st.title("🎓 Pasigarbo Student Attendance Analytics")
st.caption("Survey-Based Predictive Analytics and Decision Support System for ADSSU")
st.warning(
    "DEMO DATASET: This repository currently uses 200 simulated responses created "
    "from the questionnaire screenshots. These are not actual ADSSU student responses. "
    "Replace the CSV in the data folder with approved, genuine survey responses before "
    "reporting research findings."
)

# Sidebar filters
st.sidebar.header("Dashboard Filters")
year_options = sorted(df["Current_Year_Level"].dropna().unique().tolist())
dept_options = sorted(df["College_or_Department"].dropna().unique().tolist())
selected_years = st.sidebar.multiselect("Year level", year_options, default=year_options)
selected_depts = st.sidebar.multiselect("College / department", dept_options, default=dept_options)

filtered = df[
    df["Current_Year_Level"].isin(selected_years)
    & df["College_or_Department"].isin(selected_depts)
].copy()

if filtered.empty:
    st.info("No records match the selected filters. Please change your filters.")
    st.stop()

# Overview
st.subheader("1. Student and Attendance Overview")
attended_count = (filtered[TARGET] == "Yes, I attended.").sum()
not_attended_count = (filtered[TARGET] == "No, I did not attend.").sum()
attendance_rate = attended_count / len(filtered) * 100 if len(filtered) else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Filtered respondents", f"{len(filtered):,}")
c2.metric("Reported attended", f"{attended_count:,}")
c3.metric("Reported did not attend", f"{not_attended_count:,}")
c4.metric("Attendance share", f"{attendance_rate:.1f}%")

col1, col2 = st.columns(2)
with col1:
    status_counts = filtered[TARGET].value_counts().rename_axis("Attendance status").reset_index(name="Students")
    fig = px.pie(status_counts, names="Attendance status", values="Students",
                 title="Reported Attendance Status", hole=0.35)
    st.plotly_chart(fig, use_container_width=True)
with col2:
    by_year = filtered.groupby(["Current_Year_Level", TARGET]).size().reset_index(name="Students")
    fig = px.bar(by_year, x="Current_Year_Level", y="Students", color=TARGET,
                 barmode="group", title="Attendance Status by Year Level")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("2. Attendance Frequency")
attendees = filtered[filtered[TARGET] == "Yes, I attended."]
if not attendees.empty:
    freq_order = ["Almost every day", "Several days", "Only one day"]
    freq = attendees["Attendance_Frequency"].value_counts().reindex(freq_order, fill_value=0)
    freq_df = freq.rename_axis("Attendance frequency").reset_index(name="Students")
    freq_df["Percentage"] = freq_df["Students"] / freq_df["Students"].sum() * 100
    fig = px.bar(freq_df, x="Attendance frequency", y="Students", text="Percentage",
                 title="Frequency Among Respondents Who Attended")
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(freq_df, use_container_width=True, hide_index=True)
else:
    st.info("No attendees are included in the current filter selection.")

st.subheader("3. Factors Influencing Attendance")
factor_means = filtered[LIKERT_COLUMNS].mean().rename(index=FRIENDLY_NAMES).sort_values()
factor_df = factor_means.rename_axis("Survey factor").reset_index(name="Average rating (1–5)")
fig = px.bar(factor_df, x="Average rating (1–5)", y="Survey factor", orientation="h",
             range_x=[0, 5], title="Average Likert Rating by Factor")
st.plotly_chart(fig, use_container_width=True)
st.caption(
    "Interpretation reminder: higher transportation/distance ratings mean stronger agreement "
    "that transportation or distance affected the student's ability to attend. "
    "Higher ratings on the other statements indicate stronger agreement with those statements."
)

col1, col2 = st.columns(2)
with col1:
    dept_counts = filtered.groupby(["College_or_Department", TARGET]).size().reset_index(name="Students")
    fig = px.bar(dept_counts, x="College_or_Department", y="Students", color=TARGET,
                 barmode="group", title="Attendance Status by College / Department")
    st.plotly_chart(fig, use_container_width=True)
with col2:
    reason_df = filtered.loc[
        filtered[TARGET] == "No, I did not attend.", "Main_Reason_for_Not_Attending"
    ].value_counts().rename_axis("Reason").reset_index(name="Students")
    if not reason_df.empty:
        fig = px.bar(reason_df, x="Students", y="Reason", orientation="h",
                     title="Reported Main Reasons for Not Attending")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No non-attendees are included in the current filter selection.")

st.subheader("4. Decision Tree Predictive Analytics")
st.write(
    "The model classifies the reported attendance outcome using demographic and Likert-scale "
    "survey fields. Conditional follow-up questions (attendance frequency and reason for not "
    "attending) are excluded to avoid target leakage."
)

feature_columns = ["Current_Year_Level", "College_or_Department"] + LIKERT_COLUMNS
model_df = df[feature_columns + [TARGET]].dropna().copy()
X = model_df[feature_columns]
y = model_df[TARGET]

if y.nunique() < 2 or y.value_counts().min() < 2:
    st.error("The dataset needs at least two attendance classes with at least two records per class.")
else:
    test_size = st.slider("Test set proportion", min_value=0.20, max_value=0.40,
                          value=0.25, step=0.05)
    max_depth = st.slider("Decision Tree maximum depth", min_value=1, max_value=8,
                          value=3, step=1)
    random_state = 42

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    categorical_features = ["Current_Year_Level", "College_or_Department"]
    numeric_features = LIKERT_COLUMNS
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", "passthrough", numeric_features),
        ]
    )
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=max_depth, random_state=random_state, class_weight="balanced"
        ))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
    recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
    f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy * 100:.1f}%")
    m2.metric("Weighted precision", f"{precision * 100:.1f}%")
    m3.metric("Weighted recall", f"{recall * 100:.1f}%")
    m4.metric("Weighted F1-score", f"{f1 * 100:.1f}%")

    cm = confusion_matrix(y_test, predictions, labels=model.classes_)
    cm_fig = px.imshow(
        cm, text_auto=True, x=model.classes_, y=model.classes_,
        labels=dict(x="Predicted label", y="Actual label", color="Records"),
        title="Confusion Matrix"
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    with st.expander("View classification report"):
        report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

    # Feature importance from the fitted decision tree, mapped to transformed feature names.
    try:
        feature_names = model.named_steps["preprocessor"].get_feature_names_out()
        importances = model.named_steps["classifier"].feature_importances_
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False).head(12)
        importance_df["Feature"] = importance_df["Feature"].str.replace(
            "categorical__", "", regex=False
        ).str.replace("numeric__", "", regex=False)
        fig = px.bar(importance_df.sort_values("Importance"), x="Importance", y="Feature",
                     orientation="h", title="Top Decision Tree Feature Importances")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:
        st.info(f"Feature importance could not be displayed: {exc}")

    st.caption(
        "Model metrics are calculated from this demonstration dataset and one train/test split. "
        "They are not evidence of real-world predictive performance. Validate using genuine data "
        "and an appropriate evaluation design before including metrics in the capstone report."
    )

st.subheader("5. Explore Survey Records")
st.dataframe(filtered, use_container_width=True, hide_index=True)

csv_bytes = filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download filtered records as CSV",
    data=csv_bytes,
    file_name="pasigarbo_filtered_survey_records.csv",
    mime="text/csv"
)

st.subheader("6. Decision Support Suggestions")
st.write("Use these as planning prompts and confirm them against genuine survey findings:")
st.markdown(
    """
    - If schedule suitability or free-time ratings are low, review activity timing and possible class conflicts.
    - If transportation/distance barrier ratings are high, assess access and transportation arrangements.
    - If budget sufficiency ratings are low, consider low-cost or no-cost participation options.
    - If awareness ratings are low, improve announcements and communicate event schedules earlier.
    - If interest ratings are low, gather student feedback on activities and competitions.
    """
)

st.caption("Pasigarbo Student Attendance Analytics | ADSSU | Capstone Project 1 prototype")
