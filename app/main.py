import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from app.config import settings
from app.logging_config import logger
from app.model import model_wrapper
from app.schemas import HealthResponse, PredictRequest, PredictResponse, RootResponse

# Custom Prometheus Metrics
PREDICTION_COUNTER = Counter(
    "modelforge_predictions_total",
    "Total number of student predictions generated",
    ["prediction"],
)

PREDICTION_LATENCY = Histogram(
    "modelforge_prediction_latency_seconds",
    "Latency of model prediction execution in seconds",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager to load model on server startup.
    """
    logger.info("Initializing ModelForge application lifespan...")
    model_wrapper.load_model()
    yield
    logger.info("Shutting down ModelForge application...")


app = FastAPI(
    title=settings.APP_NAME,
    description="End-to-End MLOps & DevOps Student Performance Prediction Platform",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Instrument Prometheus metrics (/metrics endpoint)
instrumentator = Instrumentator()
instrumentator.instrument(app).expose(app, endpoint="/metrics")




@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    Structured HTTP request/response logging middleware.
    """
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000

    logger.info(
        f"Method={request.method} Path={request.url.path} "
        f"Status={response.status_code} Duration={process_time:.2f}ms"
    )
    return response


@app.get("/", response_model=RootResponse, tags=["General"])
async def root():
    """
    Root overview endpoint.
    """
    return RootResponse(
        message=f"Welcome to {settings.APP_NAME} API!",
        docs_url="/docs",
        health_url="/health",
        predict_url="/predict",
        metrics_url="/metrics",
    )


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health():
    """
    Health check verifying API readiness and model load status.
    """
    is_healthy = model_wrapper.is_loaded
    health_status = "healthy" if is_healthy else "unhealthy"
    response_content = HealthResponse(
        status=health_status,
        model_loaded=is_healthy,
        app_name=settings.APP_NAME,
        version="1.0.0",
    )

    if not is_healthy:
        logger.error("Health check failed: ML model artifact is not loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=response_content.model_dump(),
        )

    return response_content


@app.post("/predict", response_model=PredictResponse, status_code=status.HTTP_200_OK, tags=["ML Inference"])
async def predict(payload: PredictRequest):
    """
    Predict student pass outcome and probability based on study hours, attendance, and previous exam score.
    """
    start_time = time.time()
    try:
        prediction_label, probability = model_wrapper.predict(
            study_hours=payload.study_hours,
            attendance=payload.attendance,
            previous_score=payload.previous_score,
        )

        latency = time.time() - start_time
        PREDICTION_LATENCY.observe(latency)
        PREDICTION_COUNTER.labels(prediction=prediction_label).inc()

        logger.info(
            f"Prediction Output: input=({payload.study_hours}h, {payload.attendance}%, {payload.previous_score}) -> "
            f"prediction={prediction_label}, probability={probability} (latency={latency * 1000:.2f}ms)"
        )

        return PredictResponse(prediction=prediction_label, probability=probability)

    except Exception as e:
        logger.error(f"Inference error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference failed: {str(e)}",
        )
