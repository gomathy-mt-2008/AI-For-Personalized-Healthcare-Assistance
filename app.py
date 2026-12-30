"""
AI for Personalized Healthcare Assistance
-----------------------------------------
An interactive Streamlit web application that combines a locally trained
Random Forest health risk model, personalized lifestyle recommendations,
a TF-IDF symptom matcher, and dataset/model analytics. Runs 100% locally
using free, open-source Python libraries with no paid API keys required.

Disclaimer: For educational and informational purposes only; not a substitute
for professional medical advice, diagnosis, or treatment.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from data_generator import generate_patient_data

st.set_page_config(
    page_title="Personalized Healthcare AI",
    page_icon="🩺",
    layout="wide",
)

DATA_PATH = os.path.join("data", "patient_health_data.csv")
KB_PATH = os.path.join("data", "symptoms_kb.json")
FEATURE_COLS = [
    "age",
    "bmi",
    "systolic_bp",
    "diastolic_bp",
    "blood_glucose",
    "cholesterol",
    "heart_rate",
    "sleep_hours",
    "exercise_mins_week",
    "stress_level",
    "smoker_enc",
    "family_history_enc",
]


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the bundled synthetic dataset, generating it if missing."""
    if not os.path.exists(DATA_PATH):
        os.makedirs("data", exist_ok=True)
        df = generate_patient_data()
        df.to_csv(DATA_PATH, index=False)
        return df
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_symptoms_kb() -> list:
    """Load the local symptom knowledge base JSON."""
    with open(KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def train_risk_model(df: pd.DataFrame):
    """Encode categorical columns and train a Random Forest risk classifier."""
    model_df = df.copy()
    model_df["smoker_enc"] = (model_df["smoker"] == "Yes").astype(int)
    model_df["family_history_enc"] = (model_df["family_history"] == "Yes").astype(int)

    X = model_df[FEATURE_COLS]
    y = model_df["risk_level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=150, max_depth=8, random_state=42, class_weight="balanced"
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values(
        ascending=True
    )
    return clf, acc, report, importances


def build_recommendations(profile: dict, predicted_risk: str) -> list[tuple[str, str]]:
    """Generate personalized, actionable health recommendations from user inputs."""
    recs = []
    if profile["bmi"] >= 30:
        recs.append(("Weight Management", "Aim for a gradual 5–10% weight reduction through balanced calorie control and daily walking."))
    elif profile["bmi"] >= 25:
        recs.append(("Nutrition Balance", "Prioritize whole foods, lean protein, and high-fiber vegetables to support a healthy BMI."))

    if profile["systolic_bp"] >= 130 or profile["diastolic_bp"] >= 85:
        recs.append(("Blood Pressure", "Limit sodium intake (<2,300 mg/day), track BP weekly, and discuss readings with a clinician."))

    if profile["blood_glucose"] >= 100:
        recs.append(("Blood Glucose", "Reduce refined sugars and pair carbohydrates with protein/fiber to stabilize glucose levels."))

    if profile["cholesterol"] >= 200:
        recs.append(("Cholesterol", "Incorporate soluble fiber (oats, legumes) and healthy fats (nuts, olive oil) while limiting trans fats."))

    if profile["sleep_hours"] < 7:
        recs.append(("Sleep Hygiene", "Target 7–8 hours of sleep nightly; keep a consistent bedtime and avoid screens 45 minutes before bed."))

    if profile["exercise_mins_week"] < 150:
        recs.append(("Physical Activity", "Work toward at least 150 minutes of moderate aerobic activity per week (e.g., 30 min, 5 days/week)."))

    if profile["stress_level"] >= 7:
        recs.append(("Stress Reduction", "Practice daily decompression such as 10 minutes of deep breathing, mindfulness, or light stretching."))

    if profile["smoker"] == "Yes":
        recs.append(("Smoking Cessation", "Quitting smoking is one of the highest-impact steps to lower cardiovascular risk. Consider structured cessation support."))

    if predicted_risk == "High":
        recs.insert(0, ("Clinical Follow-Up", "Your profile falls in the High Risk tier. Schedule a routine preventive checkup with a healthcare professional."))
    elif not recs:
        recs.append(("Keep It Up", "Your metrics look well balanced! Maintain your current habits and continue regular annual checkups."))

    return recs


def match_symptoms(user_text: str, kb: list, top_k: int = 3) -> list[dict]:
    """Match free-text user symptoms against the local KB using TF-IDF similarity."""
    corpus = [item["symptoms"] for item in kb]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus + [user_text])
    scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

    ranked_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in ranked_indices:
        if scores[idx] > 0.05:
            item = kb[idx].copy()
            item["score"] = float(scores[idx])
            results.append(item)
    return results


def main():
    st.title("🩺 AI for Personalized Healthcare Assistance")
    st.caption(
        "Educational demo only — not a substitute for professional medical advice, diagnosis, or treatment."
    )

    df = load_dataset()
    kb = load_symptoms_kb()
    clf, acc, report, importances = train_risk_model(df)

    tab1, tab2, tab3 = st.tabs(
        ["🔍 Health Risk & Action Plan", "💬 Symptom Checker", "📊 Data & Model Insights"]
    )

    # --- TAB 1: Personalized Risk Assessment ---
    with tab1:
        st.subheader("Enter Your Health Profile")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Age", 18, 90, 38)
            bmi = st.number_input("BMI (kg/m²)", 14.0, 50.0, 24.5, step=0.1)
            heart_rate = st.slider("Resting Heart Rate (bpm)", 45, 130, 72)
            smoker = st.selectbox("Current Smoker?", ["No", "Yes"])

        with col2:
            systolic_bp = st.slider("Systolic BP (mmHg)", 85, 200, 120)
            diastolic_bp = st.slider("Diastolic BP (mmHg)", 55, 125, 78)
            blood_glucose = st.slider("Blood Glucose (mg/dL)", 65, 260, 96)
            family_history = st.selectbox("Family History of Heart/Metabolic Disease?", ["No", "Yes"])

        with col3:
            cholesterol = st.slider("Total Cholesterol (mg/dL)", 120, 340, 185)
            sleep_hours = st.slider("Sleep (hours/night)", 3.0, 10.5, 7.0, step=0.5)
            exercise_mins_week = st.slider("Exercise (mins/week)", 0, 420, 150, step=10)
            stress_level = st.slider("Stress Level (1–10)", 1, 10, 4)

        if st.button("Analyze My Health Profile", type="primary"):
            profile = {
                "age": age,
                "bmi": bmi,
                "systolic_bp": systolic_bp,
                "diastolic_bp": diastolic_bp,
                "blood_glucose": blood_glucose,
                "cholesterol": cholesterol,
                "heart_rate": heart_rate,
                "sleep_hours": sleep_hours,
                "exercise_mins_week": exercise_mins_week,
                "stress_level": stress_level,
                "smoker": smoker,
                "family_history": family_history,
            }

            input_row = pd.DataFrame(
                [
                    {
                        **{k: v for k, v in profile.items() if k not in ["smoker", "family_history"]},
                        "smoker_enc": 1 if smoker == "Yes" else 0,
                        "family_history_enc": 1 if family_history == "Yes" else 0,
                    }
                ]
            )[FEATURE_COLS]

            pred = clf.predict(input_row)[0]
            probs = dict(zip(clf.classes_, clf.predict_proba(input_row)[0]))

            st.divider()
            res_col1, res_col2 = st.columns([1, 1.4])

            with res_col1:
                color_map = {"Low": "green", "Moderate": "orange", "High": "red"}
                st.markdown(f"### Predicted Risk Level: :{color_map[pred]}[**{pred}**]")
                prob_df = pd.DataFrame(
                    {"Risk Tier": list(probs.keys()), "Probability (%)": [round(v * 100, 1) for v in probs.values()]}
                ).set_index("Risk Tier")
                st.bar_chart(prob_df)

            with res_col2:
                st.markdown("### Personalized Action Plan")
                for title, tip in build_recommendations(profile, pred):
                    st.info(f"**{title}:** {tip}")

    # --- TAB 2: Symptom Checker ---
    with tab2:
        st.subheader("Lightweight Symptom Matcher")
        st.write("Describe your symptoms in plain English to see the closest matches from the local knowledge base.")
        user_symptoms = st.text_area(
            "Symptoms (e.g., 'high fever, body aches, fatigue, dry cough')",
            placeholder="Type symptoms separated by commas or spaces...",
        )

        if st.button("Check Symptoms"):
            if not user_symptoms.strip():
                st.warning("Please enter at least one symptom.")
            else:
                matches = match_symptoms(user_symptoms, kb)
                if not matches:
                    st.info("No strong matches found. Try more specific terms (e.g., headache, nausea, fever, dizziness).")
                else:
                    for m in matches:
                        with st.expander(f"{m['condition']} — Match: {m['score']:.0%} | Urgency: {m['urgency']}", expanded=True):
                            st.write(m["guidance"])

    # --- TAB 3: Data & Model Insights ---
    with tab3:
        st.subheader("Model Performance & Synthetic Dataset Overview")
        m1, m2, m3 = st.columns(3)
        m1.metric("Dataset Records", len(df))
        m2.metric("Test Accuracy", f"{acc:.1%}")
        m3.metric("Risk Classes", df["risk_level"].nunique())

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("**Feature Importance (Random Forest)**")
            fig, ax = plt.subplots(figsize=(6, 4))
            importances.plot(kind="barh", ax=ax, color="#2a9d8f")
            ax.set_xlabel("Importance")
            st.pyplot(fig)

        with chart_col2:
            st.markdown("**Risk Class Distribution**")
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            df["risk_level"].value_counts().reindex(["Low", "Moderate", "High"]).plot(
                kind="bar", ax=ax2, color=["#2a9d8f", "#e9c46a", "#e76f51"]
            )
            ax2.set_ylabel("Patient Count")
            ax2.set_xticklabels(["Low", "Moderate", "High"], rotation=0)
            st.pyplot(fig2)

        with st.expander("Preview Sample Dataset"):
            st.dataframe(df.head(20), use_container_width=True)

        with st.expander("Detailed Classification Report"):
            st.dataframe(pd.DataFrame(report).transpose().round(2), use_container_width=True)


if __name__ == "__main__":
    main()
