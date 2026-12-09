from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import Settings
from .discovery import BrowserDiscoverer
from .provider import AIError, LunaProvider
from .schemas import (
    DiscoveryRequest,
    DiscoveryResponse,
    FollowupRequest,
    FollowupResponse,
    GenerateRequest,
    GenerateResponse,
)
from .service import QueryService


def create_app(
    settings: Settings | None = None,
    provider: LunaProvider | None = None,
    discoverer: BrowserDiscoverer | None = None,
):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_provider = provider if provider is not None else LunaProvider(settings)
        # The browser itself starts lazily on the first discovery request.
        active_discoverer = discoverer if discoverer is not None else BrowserDiscoverer(settings)
        app.state.provider = active_provider
        app.state.discoverer = active_discoverer
        app.state.service = QueryService(active_provider, active_discoverer)
        try:
            yield
        finally:
            if provider is None:
                await active_provider.close()
            if discoverer is None:
                await active_discoverer.close()

    app = FastAPI(
        title="Chatbot Performance — AI Backend",
        version="0.2.0",
        description="Discover chatbot context, generate query scenarios and optional conversation follow-ups with Luna.",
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

    @app.post("/api/v1/discovery", response_model=DiscoveryResponse)
    async def discovery(payload: DiscoveryRequest, request: Request):
        return await request.app.state.discoverer.discover(str(payload.chatbot_url))

    @app.post("/api/v1/ai/scenarios", response_model=GenerateResponse)
    async def scenarios(payload: GenerateRequest, request: Request):
        return await request.app.state.service.generate(payload)

    @app.post("/api/v1/ai/followup", response_model=FollowupResponse)
    async def followup(payload: FollowupRequest, request: Request):
        return await request.app.state.service.followup(payload)

    return app


app = create_app()

