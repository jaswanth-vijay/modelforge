import pytest
from app.model import ModelWrapper


def test_model_loading_and_inference():
    """
    Test model initialization, loading, and inference predictions.
    """
    model_wrapper = ModelWrapper()
    loaded = model_wrapper.load_model()
    assert loaded is True
    assert model_wrapper.is_loaded is True
    assert model_wrapper.model is not None

    # Test prediction for high performing student
    pred_label, proba = model_wrapper.predict(study_hours=8.0, attendance=90.0, previous_score=85.0)
    assert pred_label in ["Pass", "Fail"]
    assert 0.0 <= proba <= 1.0
    assert pred_label == "Pass"
    assert proba > 0.50

    # Test prediction for low performing student
    pred_label_low, proba_low = model_wrapper.predict(study_hours=1.0, attendance=45.0, previous_score=40.0)
    assert pred_label_low in ["Pass", "Fail"]
    assert 0.0 <= proba_low <= 1.0
    assert pred_label_low == "Fail"
    assert proba_low < 0.50
