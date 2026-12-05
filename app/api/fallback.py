import logging

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.api.handlers import SECURITY_HEADERS, ApiError, ApiState
from src.prediction.schemas import BatchRequest, FeedbackRequest, PredictionRequest

logger = logging.getLogger("fraud_api")


def _json(payload: dict, status: int = 200) -> JSONResponse:
    return JSONResponse(payload, status_code=status, headers=SECURITY_HEADERS)


async def _read_body(request: Request, state: ApiState) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        state.check_size(len(body))
    return bytes(body)


def create_fallback_app(state: ApiState | None = None) -> Starlette:
    state = state or ApiState()

    def get_route(path, action, protected=False):
        async def endpoint(request: Request):
            if protected:
                state.check_key(request.headers.get("x-api-key"))
            return _json(await run_in_threadpool(action, request))

        return Route(path, endpoint, methods=["GET"])

    def post_route(path, schema, action):
        async def endpoint(request: Request):
            state.check_key(request.headers.get("x-api-key"))
            payload = schema.model_validate_json(await _read_body(request, state))
            return _json(await run_in_threadpool(action, payload))

        return Route(path, endpoint, methods=["POST"])

    def history(request: Request) -> dict:
        try:
            limit = int(request.query_params.get("limit", 100))
            offset = int(request.query_params.get("offset", 0))
        except ValueError:
            raise ApiError(422, "limit and offset must be integers.") from None
        return state.history(limit, offset)

    async def handle_api_error(request: Request, error: ApiError):
        return _json(error.body(), error.status)

    async def handle_validation(request: Request, error: ValidationError):
        details = [
            {"field": ".".join(str(part) for part in item["loc"]), "message": item["msg"]}
            for item in error.errors(include_url=False)
        ]
        return _json(ApiError(422, "Request validation failed.", details).body(), 422)

    async def handle_http(request: Request, error: HTTPException):
        return _json(ApiError(error.status_code, str(error.detail)).body(), error.status_code)

    async def handle_unexpected(request: Request, error: Exception):
        logger.exception("Unhandled error")
        return _json(ApiError(500, "Internal server error.").body(), 500)

    return Starlette(
        routes=[
            get_route("/", lambda request: state.root()),
            get_route("/health", lambda request: state.health()),
            get_route("/model-info", lambda request: state.model_info()),
            get_route("/metrics", lambda request: state.metrics()),
            post_route("/predict", PredictionRequest, state.predict),
            post_route("/predict-batch", BatchRequest, state.predict_batch),
            get_route("/prediction-history", history, protected=True),
            post_route("/feedback", FeedbackRequest, state.feedback),
            get_route("/monitoring", lambda request: state.monitoring(), protected=True),
        ],
        exception_handlers={
            ApiError: handle_api_error,
            ValidationError: handle_validation,
            HTTPException: handle_http,
            Exception: handle_unexpected,
        },
    )
