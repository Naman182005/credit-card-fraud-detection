import logging

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.api.handlers import DESCRIPTION, SECURITY_HEADERS, TITLE, ApiError, ApiState
from src import __version__
from src.prediction.schemas import (
    BatchRequest,
    BatchResponse,
    FeedbackRequest,
    PredictionRequest,
    PredictionResponse,
)

logger = logging.getLogger("fraud_api")


def create_app(state: ApiState | None = None) -> FastAPI:
    state = state or ApiState()
    application = FastAPI(title=TITLE, description=DESCRIPTION, version=__version__)

    def authorise(x_api_key: str | None = Header(default=None)) -> None:
        state.check_key(x_api_key)

    def error_response(error: ApiError) -> JSONResponse:
        return JSONResponse(error.body(), status_code=error.status, headers=SECURITY_HEADERS)

    @application.middleware("http")
    async def guard(request: Request, call_next):
        if request.method == "POST":
            declared = request.headers.get("content-length", "")
            if not declared.isdigit():
                return error_response(ApiError(411, "A Content-Length header is required."))
            try:
                state.check_size(int(declared))
            except ApiError as error:
                return error_response(error)
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @application.exception_handler(ApiError)
    async def handle_api_error(request: Request, error: ApiError):
        return error_response(error)

    @application.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, error: RequestValidationError):
        details = [
            {"field": ".".join(str(part) for part in item["loc"]), "message": item["msg"]}
            for item in error.errors()
        ]
        return error_response(ApiError(422, "Request validation failed.", details))

    @application.exception_handler(HTTPException)
    async def handle_http(request: Request, error: HTTPException):
        return error_response(ApiError(error.status_code, str(error.detail)))

    @application.exception_handler(Exception)
    async def handle_unexpected(request: Request, error: Exception):
        logger.exception("Unhandled error")
        return error_response(ApiError(500, "Internal server error."))

    @application.get("/")
    def root():
        return state.root()

    @application.get("/health")
    def health():
        return state.health()

    @application.get("/model-info")
    def model_info():
        return state.model_info()

    @application.get("/metrics")
    def metrics():
        return state.metrics()

    @application.post("/predict", response_model=PredictionResponse, dependencies=[Depends(authorise)])
    def predict(request: PredictionRequest):
        return state.predict(request)

    @application.post("/predict-batch", response_model=BatchResponse, dependencies=[Depends(authorise)])
    def predict_batch(request: BatchRequest):
        return state.predict_batch(request)

    @application.get("/prediction-history", dependencies=[Depends(authorise)])
    def prediction_history(limit: int = 100, offset: int = 0):
        return state.history(limit, offset)

    @application.post("/feedback", dependencies=[Depends(authorise)])
    def feedback(request: FeedbackRequest):
        return state.feedback(request)

    @application.get("/monitoring", dependencies=[Depends(authorise)])
    def monitoring():
        return state.monitoring()

    return application


app = create_app()
