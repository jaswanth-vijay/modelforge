import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c



def test_root_endpoint(client):
    """
    Test GET / overview endpoint.
    """
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "Welcome to ModelForge API!" in data["message"]
    assert data["docs_url"] == "/docs"
    assert data["health_url"] == "/health"
    assert data["predict_url"] == "/predict"
    assert data["metrics_url"] == "/metrics"


def test_health_endpoint(client):
    """
    Test GET /health healthcheck endpoint.
    """
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["app_name"] == "ModelForge"


def test_predict_valid_sample(client):
    """
    Test POST /predict with standard valid payload.
    """
    payload = {
        "study_hours": 6.0,
        "attendance": 85.0,
        "previous_score": 72.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert data["prediction"] in ["Pass", "Fail"]
    assert "probability" in data
    assert isinstance(data["probability"], float)
    assert 0.0 <= data["probability"] <= 1.0


def test_predict_boundary_values(client):
    """
    Test POST /predict with boundary values (minimums and maximums).
    """
    # Minimum valid values
    payload_min = {
        "study_hours": 0.0,
        "attendance": 0.0,
        "previous_score": 0.0,
    }
    res_min = client.post("/predict", json=payload_min)
    assert res_min.status_code == 200
    data_min = res_min.json()
    assert data_min["prediction"] == "Fail"

    # Maximum valid values
    payload_max = {
        "study_hours": 24.0,
        "attendance": 100.0,
        "previous_score": 100.0,
    }
    res_max = client.post("/predict", json=payload_max)
    assert res_max.status_code == 200
    data_max = res_max.json()
    assert data_max["prediction"] == "Pass"


def test_predict_invalid_study_hours_negative(client):
    """
    Test POST /predict with negative study hours (validation error).
    """
    payload = {
        "study_hours": -2.0,
        "attendance": 85.0,
        "previous_score": 72.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_invalid_attendance_exceeds_max(client):
    """
    Test POST /predict with attendance percentage > 100%.
    """
    payload = {
        "study_hours": 6.0,
        "attendance": 110.0,
        "previous_score": 72.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_invalid_missing_fields(client):
    """
    Test POST /predict with missing required payload fields.
    """
    payload = {
        "study_hours": 6.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_metrics_endpoint(client):
    """
    Test GET /metrics endpoint returns Prometheus metrics.
    """
    response = client.get("/metrics")
    assert response.status_code == 200
    content = response.text
    assert "# HELP" in content or "http" in content or "modelforge" in content

