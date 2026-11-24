from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import Settings
from .provider import AIError, LunaProvider
from .schemas import FollowupRequest, FollowupResponse, GenerateRequest, GenerateResponse
from .service import QueryService


def create_app(settings: Settings | None = None, provider: LunaProvider | None = None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_provider = provider if provider is not None else LunaProvider(settings)
        app.state.provider = active_provider
        app.state.service = QueryService(active_provider)
        try:
            yield
        finally:
            if provider is None:
                await active_provider.close()

    app = FastAPI(
        title="Chatbot Performance — AI Backend",
        version="0.1.0",
        description="Step 1: generate query scenarios and optional conversation follow-ups with Luna.",
        lifespan=lifespan,
    )

    @app.exception_handler(AIError)
    async def ai_error_handler(request: Request, exc: AIError):
        return JSONResponse(status_code=exc.status_code, content={"error": {"code": exc.code, "message": exc.message}})

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        # Do not echo potentially sensitive conversation text or credential-bearing URLs.
        errors = [{"location": list(error["loc"]), "type": error["type"]} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"error": {"code": "invalid_request", "details": errors}})

    @app.get("/health")
    async def health(request: Request):
        return {
            "status": "ok",
            "model": settings.openai_model,
            "ai_configured": request.app.state.provider.client is not None,
        }

    @app.post("/api/v1/ai/scenarios", response_model=GenerateResponse)
    async def scenarios(payload: GenerateRequest, request: Request):
        return await request.app.state.service.generate(payload)

    @app.post("/api/v1/ai/followup", response_model=FollowupResponse)
    async def followup(payload: FollowupRequest, request: Request):
        return await request.app.state.service.followup(payload)

    return app


app = create_app()

