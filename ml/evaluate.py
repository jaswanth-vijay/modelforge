import os
import sys

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score



def evaluate_saved_model():
    """
    Load the saved model artifact and evaluate against dataset.
    """
    root_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(root_dir, "models", "student_model.pkl")
    dataset_path = os.path.join(root_dir, "ml", "dataset", "student_data.csv")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at {model_path}. Run train.py first.")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}.")

    pipeline = joblib.load(model_path)
    df = pd.read_csv(dataset_path)

    X = df[["study_hours", "attendance", "previous_score"]]
    y = df["passed"]

    predictions = pipeline.predict(X)
    probabilities = pipeline.predict_proba(X)[:, 1]

    print("=" * 60)
    print("      ModelForge ML Evaluation - Saved Model Assessment     ")
    print("=" * 60)
    print(f"Model Artifact Path: {model_path}")
    print(f"Dataset Records: {len(df)}")
    print("\nClassification Report:")
    print(classification_report(y, predictions, target_names=["Fail", "Pass"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y, predictions))
    print(f"\nOverall ROC-AUC Score: {roc_auc_score(y, probabilities):.4f}")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_saved_model()
