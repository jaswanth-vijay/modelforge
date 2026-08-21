# ModelForge — End-to-End MLOps & DevOps Platform

[![CI/CD Pipeline](https://github.com/modelforge/modelforge/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/modelforge/modelforge/actions)
[![Python Version](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![Docker Compose](https://img.shields.io/badge/Docker--Compose-v3.8-blue)](https://www.docker.com/)

**ModelForge** is a production-grade, end-to-end MLOps and DevOps platform that demonstrates how a machine-learning model can be developed, evaluated, serialized, containerized, continuously integrated, deployed, and monitored in real time.

Built specifically as an industry-standard portfolio project for AI & Data Science engineers, ModelForge encapsulates best practices across software architecture, ML engineering, automated testing, container orchestration, and operational metrics observability.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    Dev[Developer / ML Engineer] -->|Git Push| GH[GitHub Repository]
    GH -->|Trigger Workflow| GHA[GitHub Actions CI/CD]
    
    subgraph CI_CD["CI/CD Pipeline"]
        GHA -->|1. Setup Python & Cache| Dep[Dependencies Installation]
        Dep -->|2. Run ML Pipeline| Train[python ml/train.py]
        Train -->|3. Run Pytest Suite| Test[pytest]
        Test -->|4. Docker Build| DockBuild[Docker Build & Lint]
    end

    DockBuild -->|Push / Deploy| Deploy[Docker Compose / Cloud Staging]

    subgraph Production_Container_Stack["Production Container Stack"]
        Deploy -->|Containerized API| App[FastAPI Application]
        App -->|Inference Wrapper| Model[Scikit-Learn Model Artifact]
        
        App -->|Expose Metrics| Metrics[/metrics Endpoint]
        Prom[Prometheus Server] -->|Scrape Metrics 5s| Metrics
        Graf[Grafana Dashboard] -->|Query Data Source| Prom
    end

    User[Client / API User] -->|POST /predict| App
    User -->|GET /health| App
    Admin[DevOps Engineer] -->|Visualize Metrics| Graf
```

---

## ✨ Features

- 🎯 **Student Performance Prediction API**: High-accuracy binary classification model predicting student pass/fail likelihood based on daily study hours, attendance percentage, and previous exam score.
- ⚡ **Production-Ready FastAPI Backend**: Structured Pydantic v2 schemas, strict type hints, exception handling, custom CORS/middleware, and structured JSON logging.
- 🔄 **Reproducible ML Training Pipeline**: Automated feature scaling, training/test dataset splitting, metric reporting (Accuracy, Precision, Recall, F1, ROC-AUC), and `joblib` artifact serialization.
- 🧪 **Comprehensive Automated Testing**: Pytest integration and unit tests covering root metadata, health statuses, valid inference, boundary values, invalid payloads (HTTP 422), and Prometheus metric formatting.
- 🐳 **Lightweight Non-Root Dockerization**: Multi-stage build (`python:3.11-slim`) executing as a unprivileged user (`appuser`) with custom health check directives.
- 📊 **Real-Time Operational Monitoring**: Integrated Prometheus metrics server tracking HTTP throughput, endpoint latency histograms, status code distributions, prediction counts, and Pass/Fail ratios.
- 📈 **Pre-Provisioned Grafana Dashboard**: Auto-configured Grafana instance with custom visual panels for instant MLOps observability.
- 🚀 **GitHub Actions CI/CD**: Fully automated workflow performing code linting, model training verification, automated test execution, Docker container validation, and staging deployment hooks.

---

## 🛠️ Technology Stack

| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Core Language** | Python 3.11 | Modern Python with high performance and type-annotation support. |
| **Backend Framework** | FastAPI | Asynchronous, high performance, automatic OpenAPI/Swagger docs generation. |
| **Data Validation** | Pydantic v2 | Robust runtime request payload type verification and bounds enforcement. |
| **Machine Learning** | Scikit-Learn | Reproducible feature preprocessing (`StandardScaler`) and logistic classification. |
| **Serialization** | Joblib | Efficient serialization/deserialization of Scikit-Learn pipelines. |
| **Testing Suite** | Pytest / HTTPX | Industry standard test runner with HTTP integration capabilities. |
| **Containerization** | Docker | Immutable, isolated, lightweight container image build system. |
| **Orchestration** | Docker Compose | Multi-container environment linking FastAPI, Prometheus, and Grafana. |
| **Metrics Collection**| Prometheus | Pull-based time-series metrics monitoring system. |
| **Visualization** | Grafana | Industry-standard operational dashboards for MLOps observability. |
| **Automation** | GitHub Actions | Continuous integration and deployment workflow automation. |

---

## 📁 Project Structure

```text
modelforge/
│
├── app/                        # FastAPI Application Core
│   ├── __init__.py
│   ├── main.py                 # FastAPI endpoints, middleware & lifespan
│   ├── model.py                # Model loader & inference wrapper singleton
│   ├── schemas.py              # Pydantic request & response schemas
│   ├── config.py               # Application environment configuration
│   └── logging_config.py       # Structured logging setup
│
├── ml/                         # Machine Learning Pipeline
│   ├── __init__.py
│   ├── train.py                # Reproducible training & serialization script
│   ├── evaluate.py             # Standalone model evaluation & report generator
│   └── dataset/
│       └── generate_dataset.py # Synthetic student dataset generator
│
├── models/                     # ML Model Artifacts
│   └── student_model.pkl       # Serialized Scikit-Learn pipeline
│
├── tests/                      # Automated Testing Suite
│   ├── __init__.py
│   ├── test_api.py             # API endpoint integration tests
│   └── test_model.py           # ML Model unit tests
│
├── monitoring/                 # Monitoring & Observability Stack
│   ├── prometheus.yml          # Prometheus target scrape configuration
│   └── grafana/
│       ├── provisioning/       # Automatic Grafana datasource & dashboard loading
│       │   ├── datasources/
│       │   └── dashboards/
│       └── dashboards/
│           └── modelforge_dashboard.json # Visual MLOps dashboard spec
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml           # GitHub Actions CI/CD pipeline
│
├── Dockerfile                  # Multi-stage production container build
├── docker-compose.yml          # FastAPI + Prometheus + Grafana stack
├── requirements.txt            # Python package dependencies
├── .env.example                # Environment variables template
├── .env                        # Local environment settings (ignored by git)
├── .gitignore                  # Git exclude specifications
├── .dockerignore               # Docker build exclude specifications
└── README.md                   # Platform documentation
```

---

## 🚀 Quickstart & Local Setup

### 1. Prerequisites
- Python 3.11+
- Git
- Docker & Docker Compose (Optional for container stack)

### 2. Clone & Virtual Environment Setup
```bash
git clone https://github.com/modelforge/modelforge.git
cd modelforge

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Train Machine Learning Model
Train the model pipeline and serialize the model artifact to `models/student_model.pkl`:
```bash
python ml/train.py
```

*Output:*
```text
============================================================
      ModelForge ML Pipeline - Training & Serialization     
============================================================
[1/6] Loading existing dataset...
[2/6] Splitting dataset into 80% train and 20% test sets...
[3/6] Building Scikit-Learn Pipeline (StandardScaler + LogisticRegression)...
[4/6] Training model...
[5/6] Evaluating model on test set...

----------------------------------------
        EVALUATION METRICS REPORT        
----------------------------------------
  Accuracy  : 93.75%
  Precision : 94.12%
  Recall    : 94.81%
  F1-Score  : 94.46%
  ROC-AUC   : 98.42%
----------------------------------------

[6/6] Saved trained model pipeline to: models/student_model.pkl
============================================================
```

### 4. Run Tests
Execute the full pytest suite:
```bash
pytest -v
```

### 5. Launch FastAPI Locally
```bash
uvicorn app.main:app --reload --port 8000
```
Visit the interactive Swagger UI at: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📡 API Reference & Usage

### 1. API Overview
- **URL**: `GET /`
- **Response**:
```json
{
  "message": "Welcome to ModelForge API!",
  "docs_url": "/docs",
  "health_url": "/health",
  "predict_url": "/predict",
  "metrics_url": "/metrics"
}
```

### 2. Health Check
- **URL**: `GET /health`
- **Response** (`200 OK`):
```json
{
  "status": "healthy",
  "model_loaded": true,
  "app_name": "ModelForge",
  "version": "1.0.0"
}
```

### 3. Make Prediction
- **URL**: `POST /predict`
- **Content-Type**: `application/json`
- **Request Body**:
```json
{
  "study_hours": 6.0,
  "attendance": 85.0,
  "previous_score": 72.0
}
```
- **Response** (`200 OK`):
```json
{
  "prediction": "Pass",
  "probability": 0.9142
}
```

### 4. Prometheus Metrics
- **URL**: `GET /metrics`
- **Response**: Standard Prometheus metric text format.

---

## 🐳 Docker & Docker Compose Deployment

### Single Docker Container
Build and run the ModelForge container standalone:
```bash
# Build image
docker build -t modelforge:latest .

# Run container
docker run -d -p 8000:8000 --name modelforge-app modelforge:latest
```

### Complete Stack (FastAPI + Prometheus + Grafana)
Launch the complete MLOps environment with one command:
```bash
docker compose up --build -d
```

#### Service Endpoints:
- **ModelForge API**: [http://localhost:8000](http://localhost:8000) (Docs: [http://localhost:8000/docs](http://localhost:8000/docs))
- **Prometheus Metrics UI**: [http://localhost:9090](http://localhost:9090)
- **Grafana Dashboard UI**: [http://localhost:3000](http://localhost:3000) (*Credentials*: `admin` / `admin`)

---

## 📊 Prometheus & Grafana Monitoring

ModelForge exposes custom Prometheus metrics:
- `modelforge_predictions_total`: Counter tracking total inference requests labeled by output (`Pass` vs `Fail`).
- `modelforge_prediction_latency_seconds`: Histogram measuring execution duration of inference calls.
- `http_requests_total`: Counter tracking all incoming HTTP requests grouped by method, path, and status code.

The Grafana instance automatically loads the **ModelForge MLOps & Operational Monitoring** dashboard with visual panels for:
1. **Total API Throughput**
2. **Total Model Predictions**
3. **Average Request Latency (ms)**
4. **HTTP Error Distribution (4xx/5xx)**
5. **Request Rate by Endpoint**
6. **Pass vs Fail Prediction Breakdown**

---

## 🔄 CI/CD Pipeline Workflow

The project includes a GitHub Actions automation workflow in `.github/workflows/ci-cd.yml`.

### Pipeline Execution Steps:
1. **Source Code Checkout**: Pulls latest repository code.
2. **Environment Setup**: Provisions Python 3.11 with `pip` dependency caching.
3. **Dependency Installation**: Installs all required packages from `requirements.txt`.
4. **Reproducible ML Pipeline Verification**: Executes `python ml/train.py` to confirm training pipeline integrity.
5. **Automated Unit & Integration Testing**: Runs `pytest` suite to verify system functionality.
6. **Docker Build & Image Linting**: Verifies multi-stage Docker container compilation without errors.
7. **Staging Deployment Hook**: Simulates automated deployment to cloud infrastructure.

---

## 🔮 Future Architecture & Expansion Roadmap

ModelForge is engineered with a modular architecture ready for Enterprise Cloud & MLOps scaling:

```mermaid
flowchart LR
    subgraph CI_CD["GitHub Actions"]
        GH[GitHub] --> Build[Docker Build]
    end

    subgraph Registry["Container Registry"]
        Build --> ECR[AWS ECR / Docker Hub]
    end

    subgraph Cloud_Infrastructure["Cloud Infrastructure (AWS / GCP)"]
        ECR --> K8s[Kubernetes Cluster / EKS]
        
        subgraph K8s_Pods["Kubernetes Deployment"]
            K8s --> Pod1[ModelForge Pod 1]
            K8s --> Pod2[ModelForge Pod 2]
            K8s --> Ingress[Ingress Controller / ALB]
        end
        
        subgraph MLOps_Governance["MLOps & Data Governance"]
            MLflow[MLflow Model Registry] --> Pod1
            DVC[DVC Data Versioning] --> MLflow
            Drift[Evidently AI Data Drift Monitor] --> Pod1
        end

        subgraph Observability["Enterprise Observability"]
            Pod1 --> Prom[Prometheus Operator]
            Prom --> Graf[Grafana Dashboards]
            Prom --> AlertManager[AlertManager / Slack Notifications]
        end
    end
```

### Planned System Enhancements:
1. **MLflow Integration**: Experiment tracking, artifact versioning, and transition stages (Staging -> Production).
2. **Automated Model Retraining**: Trigger retraining pipelines automatically when data drift or performance degradation is detected.
3. **Kubernetes (K8s) Deployment**: Helm charts and Kubernetes manifests for auto-scaling pods under high load.
4. **Infrastructure as Code (IaC)**: Terraform modules to provision AWS EKS, S3 model buckets, and RDS databases.
5. **Data & Concept Drift Monitoring**: Evidently AI integration to compare production inference payloads against baseline training distributions.
