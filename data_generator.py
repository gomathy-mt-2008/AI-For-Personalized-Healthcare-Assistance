"""
Synthetic Healthcare Dataset Generator
Generates a realistic, reproducible dataset of patient demographics, vitals,
lifestyle habits, and derived cardiovascular/metabolic health risk levels.
"""

import os
import numpy as np
import pandas as pd


def generate_patient_data(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic patient health dataset with Low/Moderate/High risk labels."""
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 80, size=n_samples)
    gender = rng.choice(["Female", "Male", "Other"], size=n_samples, p=[0.49, 0.49, 0.02])
    bmi = np.round(np.clip(rng.normal(26.5, 5.2, size=n_samples), 16.0, 48.0), 1)
    systolic_bp = np.round(np.clip(rng.normal(122, 18, size=n_samples) + (age - 40) * 0.35, 85, 200)).astype(int)
    diastolic_bp = np.round(np.clip(systolic_bp * 0.65 + rng.normal(0, 5, size=n_samples), 55, 120)).astype(int)
    blood_glucose = np.round(np.clip(rng.normal(102, 28, size=n_samples) + (bmi - 25) * 1.4, 65, 260)).astype(int)
    cholesterol = np.round(np.clip(rng.normal(195, 38, size=n_samples) + (age - 40) * 0.5, 120, 340)).astype(int)
    heart_rate = np.round(np.clip(rng.normal(74, 11, size=n_samples), 48, 120)).astype(int)
    sleep_hours = np.round(np.clip(rng.normal(6.9, 1.3, size=n_samples), 3.0, 10.5), 1)
    exercise_mins_week = np.round(np.clip(rng.normal(140, 85, size=n_samples), 0, 420)).astype(int)
    stress_level = rng.integers(1, 11, size=n_samples)
    smoker = rng.choice(["No", "Yes"], size=n_samples, p=[0.78, 0.22])
    family_history = rng.choice(["No", "Yes"], size=n_samples, p=[0.65, 0.35])

    # Compute a composite health risk score based on clinical heuristics + mild noise
    risk_score = (
        (age >= 55).astype(int) * 2
        + ((age >= 40) & (age < 55)).astype(int) * 1
        + (bmi >= 30).astype(int) * 2
        + ((bmi >= 25) & (bmi < 30)).astype(int) * 1
        + (systolic_bp >= 140).astype(int) * 2
        + ((systolic_bp >= 130) & (systolic_bp < 140)).astype(int) * 1
        + (blood_glucose >= 126).astype(int) * 2
        + ((blood_glucose >= 100) & (blood_glucose < 126)).astype(int) * 1
        + (cholesterol >= 240).astype(int) * 2
        + ((cholesterol >= 200) & (cholesterol < 240)).astype(int) * 1
        + (sleep_hours < 6.0).astype(int) * 1
        + (exercise_mins_week < 90).astype(int) * 1
        + (stress_level >= 7).astype(int) * 1
        + (smoker == "Yes").astype(int) * 2
        + (family_history == "Yes").astype(int) * 1
        + rng.normal(0, 0.6, size=n_samples)
    )

    risk_level = np.where(risk_score >= 8.0, "High", np.where(risk_score >= 4.5, "Moderate", "Low"))

    df = pd.DataFrame(
        {
            "age": age,
            "gender": gender,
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
            "risk_level": risk_level,
        }
    )
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    dataset = generate_patient_data()
    output_path = os.path.join("data", "patient_health_data.csv")
    dataset.to_csv(output_path, index=False)
    print(f"Saved {len(dataset)} records to {output_path}")
