import os
import joblib
import pandas as pd
from app.config import settings
from app.logging_config import logger


class ModelWrapper:
    """
    Wrapper for loading and executing scikit-learn student performance model.
    """

    def __init__(self, model_path: str = None):
        if model_path is None:
            # Resolve absolute path relative to project root
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.model_path = os.path.join(base_dir, settings.MODEL_PATH)
        else:
            self.model_path = model_path

        self.model = None
        self.is_loaded = False
        self.load_model()


    def load_model(self) -> bool:
        """
        Load serialized model artifact from disk. Auto-trains if missing.
        """
        try:
            if not os.path.exists(self.model_path):
                logger.warning(
                    f"Model artifact not found at {self.model_path}. Initiating automatic training..."
                )
                from ml.train import train_model

                train_model()

            logger.info(f"Loading ML model artifact from: {self.model_path}")
            self.model = joblib.load(self.model_path)
            self.is_loaded = True
            logger.info("ML model pipeline successfully loaded into memory.")
            return True
        except Exception as e:
            logger.error(f"Failed to load ML model artifact: {str(e)}", exc_info=True)
            self.is_loaded = False
            self.model = None
            return False

    def predict(self, study_hours: float, attendance: float, previous_score: float):
        """
        Predict student pass outcome and passing probability.
        """
        if not self.is_loaded or self.model is None:
            # Attempt reloading
            if not self.load_model():
                raise RuntimeError("ML model is not loaded and cannot serve inference requests.")

        input_data = pd.DataFrame(
            [
                {
                    "study_hours": study_hours,
                    "attendance": attendance,
                    "previous_score": previous_score,
                }
            ]
        )

        prediction_class = self.model.predict(input_data)[0]
        probabilities = self.model.predict_proba(input_data)[0]

        # Probability for Class 1 (Pass)
        pass_probability = float(probabilities[1])
        prediction_label = "Pass" if prediction_class == 1 else "Fail"

        return prediction_label, round(pass_probability, 4)


# Global singleton instance
model_wrapper = ModelWrapper()
