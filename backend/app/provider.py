import asyncio
import json
from contextlib import asynccontextmanager

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from .config import Settings
from .schemas import Model, Usage


class AIError(Exception):
    def __init__(self, code: str, message: str, status_code: int):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class LunaProvider:
    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        self.model = settings.openai_model
        self._slots = asyncio.Semaphore(settings.ai_max_concurrent_calls)
        self.client = client
        if self.client is None and settings.openai_api_key.get_secret_value().strip():
            self.client = AsyncOpenAI(
                api_key=settings.openai_api_key.get_secret_value(),
                timeout=settings.openai_timeout_seconds,
                max_retries=1,
            )

    @asynccontextmanager
    async def _slot(self):
        try:
            await asyncio.wait_for(self._slots.acquire(), timeout=2)
        except asyncio.TimeoutError:
            raise AIError("ai_busy", "AI generation is busy. Retry shortly.", 503) from None
        try:
            yield
        finally:
            self._slots.release()

    def ensure_configured(self):
        if self.client is None:
            raise AIError("ai_not_configured", "Set OPENAI_API_KEY in the project .env file.", 503)

    async def generate(self, instructions: str, payload: dict, schema: type[Model]):
        self.ensure_configured()
        try:
            async with self._slot():
                response = await self.client.responses.parse(
                    model=self.model,
                    instructions=instructions,
                    input=json.dumps(payload, ensure_ascii=False),
                    text_format=schema,
                    reasoning={"effort": "none"},
                    max_output_tokens=self.settings.ai_max_output_tokens,
                    store=False,
                )
        except APITimeoutError:
            raise AIError("ai_timeout", "AI generation timed out.", 504) from None
        except RateLimitError:
            raise AIError("ai_rate_limited", "The AI provider rate limit was reached.", 503) from None
        except APIConnectionError:
            raise AIError("ai_connection_error", "Could not connect to the AI provider.", 503) from None
        except APIStatusError:
            raise AIError("ai_provider_error", "The AI provider rejected the request. Check server configuration and model access.", 502) from None
        except (ValidationError, ValueError):
            raise AIError("ai_invalid_output", "The AI provider returned invalid structured output.", 502) from None

        if response.status != "completed":
            raise AIError("ai_incomplete", "AI generation did not complete. Try a smaller batch.", 502)
        for item in response.output:
            for content in getattr(item, "content", []):
                if getattr(content, "type", None) == "refusal":
                    raise AIError("ai_refusal", "The AI provider declined this generation request.", 502)
        if response.output_parsed is None:
            raise AIError("ai_invalid_output", "The AI provider returned no structured output.", 502)
        try:
            parsed = schema.model_validate(response.output_parsed)
        except ValidationError:
            raise AIError("ai_invalid_output", "Generated data failed validation.", 502) from None
        usage = Usage()
        if response.usage is not None:
            usage = Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                total_tokens=response.usage.total_tokens,
            )
        return parsed, usage

    async def close(self):
        if self.client is not None:
            await self.client.close()

