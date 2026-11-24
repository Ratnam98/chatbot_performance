from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.provider import LunaProvider
from backend.app.schemas import NextQuery, QueryScenario, ScenarioBatch


def settings():
    return Settings(_env_file=None, openai_api_key="")


def scenario(query="What delivery options do you offer?"):
    return QueryScenario(topic="Delivery", intent="Understand delivery options", query=query)


def provider_for(parsed, status="completed", output=None):
    response = SimpleNamespace(
        status=status, output=output or [], output_parsed=parsed,
        usage=SimpleNamespace(input_tokens=120, output_tokens=40, total_tokens=160),
    )
    client = SimpleNamespace(responses=SimpleNamespace(parse=AsyncMock(return_value=response)))
    return LunaProvider(settings(), client=client)


def history_request(mode="adaptive"):
    return {
        "scenario": scenario().model_dump(),
        "history": [
            {"role": "user", "content": scenario().query},
            {"role": "assistant", "content": "Standard and express delivery are available."},
        ],
        "mode": mode,
    }


def test_generation_schema_usage_and_context():
    provider = provider_for(ScenarioBatch(scenarios=[scenario()]))
    with TestClient(create_app(settings(), provider)) as client:
        response = client.post("/api/v1/ai/scenarios", json={
            "chatbot_url": "https://example.com/chat", "count": 1,
            "chatbot_context": "Retail support chatbot for deliveries and returns.",
        })
    assert response.status_code == 200
    assert response.json()["usage"]["total_tokens"] == 160
    assert response.json()["context_source"] == "provided"
    assert response.json()["warnings"] == []
    args = provider.client.responses.parse.call_args.kwargs
    assert args["model"] == "gpt-6-luna"
    assert args["store"] is False
    assert args["reasoning"] == {"effort": "none"}


def test_url_only_is_explicitly_unverified():
    with TestClient(create_app(settings(), provider_for(ScenarioBatch(scenarios=[scenario()])))) as client:
        response = client.post("/api/v1/ai/scenarios", json={"chatbot_url": "https://example.com", "count": 1})
    assert response.json()["context_source"] == "url_only"
    assert response.json()["warnings"]


@pytest.mark.parametrize("count", [0, 26, -1, True, 1.5])
def test_invalid_batch_never_calls_provider(count):
    provider = provider_for(None)
    with TestClient(create_app(settings(), provider)) as client:
        response = client.post("/api/v1/ai/scenarios", json={"chatbot_url": "https://example.com", "count": count})
    assert response.status_code == 422
    provider.client.responses.parse.assert_not_called()


def test_missing_key_is_honest_and_exact_repeat_still_works():
    with TestClient(create_app(settings())) as client:
        assert client.get("/health").json()["ai_configured"] is False
        assert client.post("/api/v1/ai/scenarios", json={"chatbot_url": "https://example.com"}).status_code == 503
        result = client.post("/api/v1/ai/followup", json=history_request("repeat_exact"))
    assert result.status_code == 200
    assert result.json()["query"] == scenario().query
    assert result.json()["usage"]["total_tokens"] == 0


def test_followup_receives_real_conversation():
    provider = provider_for(NextQuery(query="How long does express delivery take?"))
    with TestClient(create_app(settings(), provider)) as client:
        result = client.post("/api/v1/ai/followup", json=history_request())
    assert result.status_code == 200
    assert result.json()["source"] == "ai"
    assert "Standard and express" in provider.client.responses.parse.call_args.kwargs["input"]


def test_invalid_history_rejected_before_generation():
    provider = provider_for(None)
    payload = history_request()
    payload["history"] = list(reversed(payload["history"]))
    with TestClient(create_app(settings(), provider)) as client:
        assert client.post("/api/v1/ai/followup", json=payload).status_code == 422
    provider.client.responses.parse.assert_not_called()


@pytest.mark.parametrize("parsed,status,code", [
    (None, "completed", "ai_invalid_output"),
    (None, "incomplete", "ai_incomplete"),
    (ScenarioBatch(scenarios=[scenario()]), "completed", "ai_wrong_count"),
    (ScenarioBatch(scenarios=[scenario(), scenario()]), "completed", "ai_duplicate_queries"),
])
def test_generation_failure_is_not_fabricated_success(parsed, status, code):
    with TestClient(create_app(settings(), provider_for(parsed, status))) as client:
        result = client.post("/api/v1/ai/scenarios", json={"chatbot_url": "https://example.com", "count": 2})
    assert result.status_code == 502
    assert result.json()["error"]["code"] == code


def test_refusal_is_reported():
    refusal = SimpleNamespace(content=[SimpleNamespace(type="refusal")])
    with TestClient(create_app(settings(), provider_for(None, output=[refusal]))) as client:
        result = client.post("/api/v1/ai/scenarios", json={"chatbot_url": "https://example.com"})
    assert result.json()["error"]["code"] == "ai_refusal"


def test_credentials_are_not_echoed_in_validation_errors():
    with TestClient(create_app(settings())) as client:
        result = client.post("/api/v1/ai/scenarios", json={"chatbot_url": "https://user:secret@example.com"})
    assert result.status_code == 422
    assert "secret" not in result.text

