import os
import numpy as np
import pandas as pd


def generate_student_dataset(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate synthetic student performance dataset.

    Features:
        study_hours: Daily study hours (0.5 to 12.0)
        attendance: Attendance percentage (40.0 to 100.0)
        previous_score: Score in previous exam (35.0 to 100.0)
        passed: Target label (1 = Pass, 0 = Fail)
    """
    np.random.seed(random_state)

    study_hours = np.random.uniform(0.5, 12.0, n_samples)
    attendance = np.random.uniform(40.0, 100.0, n_samples)
    previous_score = np.random.uniform(35.0, 100.0, n_samples)

    # Logit calculation for realistic student outcome distribution
    logit = (
        -8.5
        + 0.55 * study_hours
        + 0.065 * attendance
        + 0.045 * previous_score
        + np.random.normal(0, 0.6, n_samples)
    )

    probabilities = 1 / (1 + np.exp(-logit))
    passed = (probabilities >= 0.5).astype(int)

    df = pd.DataFrame(
        {
            "study_hours": np.round(study_hours, 1),
            "attendance": np.round(attendance, 1),
            "previous_score": np.round(previous_score, 1),
            "passed": passed,
        }
    )

    return df


def main():
    output_dir = os.path.join(os.path.dirname(__file__))
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "student_data.csv")

    df = generate_student_dataset(n_samples=1200)
    df.to_csv(output_path, index=False)
    print(f"[Dataset] Generated {len(df)} records at: {output_path}")
    print(df.head())
    print("\nTarget Distribution:")
    print(df["passed"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
