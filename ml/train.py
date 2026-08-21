import os
import sys

# Ensure project root is in sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Import dataset generator fallback
from ml.dataset.generate_dataset import generate_student_dataset



def train_model():
    """
    Train student performance prediction model pipeline and save model artifact.
    """
    print("=" * 60)
    print("      ModelForge ML Pipeline - Training & Serialization     ")
    print("=" * 60)

    # 1. Load or generate dataset
    dataset_path = os.path.join(os.path.dirname(__file__), "dataset", "student_data.csv")
    if os.path.exists(dataset_path):
        print(f"[1/6] Loading existing dataset from {dataset_path}...")
        df = pd.read_csv(dataset_path)
    else:
        print("[1/6] Dataset file not found. Generating new synthetic dataset...")
        df = generate_student_dataset(n_samples=1200)
        os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
        df.to_csv(dataset_path, index=False)

    # 2. Features and Target
    feature_cols = ["study_hours", "attendance", "previous_score"]
    X = df[feature_cols]
    y = df["passed"]

    # 3. Train / Test Split
    print("[2/6] Splitting dataset into 80% train and 20% test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 4. Pipeline Construction (Preprocessing + Classifier)
    print("[3/6] Building Scikit-Learn Pipeline (StandardScaler + LogisticRegression)...")
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42, C=1.0, max_iter=1000)),
        ]
    )

    # 5. Model Fitting
    print("[4/6] Training model...")
    pipeline.fit(X_train, y_train)

    # 6. Evaluation
    print("[5/6] Evaluating model on test set...")
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    print("\n" + "-" * 40)
    print("        EVALUATION METRICS REPORT        ")
    print("-" * 40)
    print(f"  Accuracy  : {accuracy * 100:.2f}%")
    print(f"  Precision : {precision * 100:.2f}%")
    print(f"  Recall    : {recall * 100:.2f}%")
    print(f"  F1-Score  : {f1 * 100:.2f}%")
    print(f"  ROC-AUC   : {roc_auc * 100:.2f}%")
    print("-" * 40 + "\n")

    # 7. Save Model Artifact
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    os.makedirs(models_dir, exist_ok=True)
    model_artifact_path = os.path.join(models_dir, "student_model.pkl")

    joblib.dump(pipeline, model_artifact_path)
    print(f"[6/6] Saved trained model pipeline to: {model_artifact_path}")
    print("=" * 60)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "model_path": model_artifact_path,
    }


if __name__ == "__main__":
    train_model()
