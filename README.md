# AI for Personalized Healthcare Assistance

An interactive, open-source Python web application that demonstrates personalized health risk assessment, actionable lifestyle recommendations, and local symptom matching — built with zero paid API keys or external subscriptions.

## Features
- **Health Risk Predictor:** Random Forest classifier trained on patient vitals, demographics, and lifestyle inputs to estimate `Low`, `Moderate`, or `High` risk with probability breakdowns.
- **Personalized Action Plan:** Rule-augmented recommendations tailored to each user's specific risk factors (BMI, blood pressure, glucose, cholesterol, sleep, exercise, stress, smoking).
- **Lightweight Symptom Checker:** TF-IDF + cosine similarity matcher against a bundled local symptom knowledge base.
- **Data & Model Insights:** Live evaluation metrics, feature importance chart, risk class distribution, and dataset preview.

## Tech Stack
- **UI:** Streamlit
- **Data Processing:** pandas, NumPy
- **Machine Learning & NLP:** scikit-learn (Random Forest, TF-IDF, cosine similarity)
- **Visualization:** Matplotlib

## Project Structure
```text
personalized_healthcare_ai/
├── app.py                     # Main Streamlit application
├── data_generator.py          # Synthetic patient dataset generator
├── requirements.txt           # Open-source Python dependencies
├── README.md                  # Project documentation
└── data/
    ├── patient_health_data.csv  # Pre-generated sample dataset (600 records)
    └── symptoms_kb.json         # Local symptom knowledge base
```

## Setup & Run
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate the synthetic dataset
python data_generator.py

# 3. Launch the Streamlit app
streamlit run app.py
```

## Disclaimer
This project uses synthetic data and is intended strictly for educational and portfolio demonstration purposes. It does not provide medical advice, diagnosis, or treatment.
