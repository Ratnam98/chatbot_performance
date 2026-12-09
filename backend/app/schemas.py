from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

ShortText = Annotated[str, Field(min_length=1, max_length=500)]
QueryText = Annotated[str, Field(min_length=1, max_length=2000)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Usage(Model):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class QueryScenario(Model):
    topic: ShortText
    intent: ShortText
    query: QueryText


class ScenarioBatch(Model):
    scenarios: list[QueryScenario] = Field(min_length=1, max_length=25)


class GenerateRequest(Model):
    chatbot_url: HttpUrl
    # Browser discovery will supply this automatically in a later step.
    chatbot_context: Annotated[str, Field(min_length=1, max_length=12000)] | None = None
    count: int = Field(default=5, ge=1, le=25, strict=True)
    language: ShortText = "English"
    focus: ShortText | None = None
    # When no context is supplied, visit the URL in a headless browser to discover it.
    discover: bool = True

    @model_validator(mode="after")
    def reject_credentials(self):
        if self.chatbot_url.username or self.chatbot_url.password:
            raise ValueError("Use a URL without embedded credentials.")
        return self


class GenerateResponse(Model):
    batch_id: str
    model: str
    context_source: Literal["provided", "discovered", "url_only"]
    warnings: list[str]
    scenarios: list[QueryScenario]
    usage: Usage


class DiscoveryRequest(Model):
    chatbot_url: HttpUrl

    @model_validator(mode="after")
    def reject_credentials(self):
        if self.chatbot_url.username or self.chatbot_url.password:
            raise ValueError("Use a URL without embedded credentials.")
        return self


class ChatSignals(Model):
    chat_input_detected: bool
    input_hints: list[str]
    widget_providers: list[str]


class DiscoveryResponse(Model):
    requested_url: str
    final_url: str
    http_status: int | None
    title: str | None
    description: str | None
    language: str | None
    signals: ChatSignals
    context: str
    warnings: list[str]
    elapsed_ms: int


class Turn(Model):
    role: Literal["user", "assistant"]
    content: Annotated[str, Field(min_length=1, max_length=8000)]


class FollowupRequest(Model):
    scenario: QueryScenario
    history: list[Turn] = Field(min_length=2, max_length=20)
    mode: Literal["adaptive", "repeat_exact"] = "adaptive"
    language: ShortText = "English"

    @model_validator(mode="after")
    def validate_history(self):
        for index, turn in enumerate(self.history):
            expected = "user" if index % 2 == 0 else "assistant"
            if turn.role != expected:
                raise ValueError("History must alternate user and assistant, starting with user.")
        if self.history[-1].role != "assistant":
            raise ValueError("Wait for an assistant answer before generating a follow-up.")
        if self.history[0].content != self.scenario.query:
            raise ValueError("The first user turn must match the scenario query.")
        return self


class NextQuery(Model):
    query: QueryText


class FollowupResponse(Model):
    query: str
    source: Literal["ai", "exact_repeat"]
    model: str | None
    usage: Usage

