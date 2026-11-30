# Chatbot Performance — AI Backend

First implementation step: generate realistic chatbot query scenarios with GPT-6 Luna and optionally generate follow-ups from actual conversation history. Detailed personas are deferred; topic, intent, and query are sufficient for the initial performance workload.

## Architecture flow

```mermaid
flowchart TD
    Client["API client / Swagger UI"] --> API["FastAPI: request validation"]
    API --> Route{"Endpoint / mode"}
    Route -->|POST /api/v1/ai/scenarios| Scenarios["QueryService: build scenario prompt"]
    Route -->|POST /api/v1/ai/followup: adaptive| Followup["QueryService: build prompt from conversation history"]
    Route -->|POST /api/v1/ai/followup: repeat_exact| Repeat["Return original query with zero token usage"]
    Scenarios --> Provider["LunaProvider: configuration check and concurrency limit"]
    Followup --> Provider
    Config["Settings from environment / .env"] --> Provider
    Provider --> OpenAI["OpenAI Responses API: GPT-6 Luna, structured output"]
    OpenAI --> Parsed["Validate completion and structured output; extract token usage"]
    Parsed --> Result["QueryService: assemble response; check scenario count and duplicates for batches"]
    Result --> Response["JSON response: scenarios or next query, model and token usage"]
    Repeat --> Response
    Response --> Client
    API -->|Invalid request| Error["JSON error response"]
    Provider -->|Configuration, capacity or provider failure| Error
    Parsed -->|Incomplete, refused or invalid output| Error
    Result -->|Wrong count or duplicate queries| Error
    Error --> Client
    Route -->|GET /health| Health["Report model and AI configuration status"]
    Health --> Client
```

This flow describes the current AI query-generation backend. The chatbot URL is request data; the backend does not visit the target chatbot. Browser discovery, virtual-user orchestration, workload storage, chatbot execution, timing measurements, and performance reports are planned components and are not implemented yet.

## Run locally (PowerShell, Python 3.10+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.lock.txt
Copy-Item .env.example .env
# Edit .env locally and set OPENAI_API_KEY. Do not paste the key into chat.
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation: <http://127.0.0.1:8000/docs>

The lock file records the tested local development environment. `requirements.txt` and `requirements-dev.txt` declare the supported dependency ranges for deliberate upgrades.

`GET /health` works without a key and reports whether AI is configured. This does not verify model access or available quota. AI endpoints return a configuration error when no key is set; they do not substitute fake generated data. Bind to localhost for this development step; authentication and production deployment are not included yet.

## Generate scenarios

`POST /api/v1/ai/scenarios`

```json
{
  "chatbot_url": "https://example.com/chat",
  "chatbot_context": "A retail support chatbot that answers delivery and return questions.",
  "count": 5,
  "language": "English",
  "focus": "Vary short questions and detailed requests."
}
```

Returns a batch ID, structured `topic` / `intent` / `query` scenarios, model, token usage, and context provenance. The context is optional. Without it, queries are explicitly marked exploratory: this component does not visit or discover the chatbot yet. Browser discovery will later populate context automatically, keeping the final user flow URL-only.

A request generates 1–25 scenarios to bound output size and cost. This is a generation batch limit, not a virtual-user limit. A later orchestrator will request batches to supply 1,000 or more users, assign stable session IDs, save workloads, and regulate generation concurrency. Batch IDs are correlation identifiers only; no persistent storage is implemented in this step. Cross-batch deduplication belongs in that orchestrator.

## Optional follow-ups and exact repeats

`POST /api/v1/ai/followup`

```json
{
  "scenario": {
    "topic": "Delivery",
    "intent": "Understand delivery options",
    "query": "What delivery options do you offer?"
  },
  "history": [
    {"role": "user", "content": "What delivery options do you offer?"},
    {"role": "assistant", "content": "Standard and express delivery are available."}
  ],
  "mode": "adaptive",
  "language": "English"
}
```

`adaptive` generates a new user question informed by the actual answer. `repeat_exact` returns the original question verbatim and makes no LLM call. For cross-session repeated-question tests, reuse a saved scenario's query across independent sessions. Replaying saved queries is also preferable when comparing two performance runs.

Conversation history must alternate user and assistant, start with the scenario's query, and end with an assistant answer. There is a 20-message limit for this initial bounded API. Longer conversations will need explicit history-window handling rather than silently discarding context.

## Boundaries and cost behavior

- This step implements AI query generation only. It does not launch browsers, generate load, measure TTFT, check answer completion, or produce performance reports.
- The future executor must measure query submission to first visible answer and answer completion separately from AI-generation latency. AI-generation bottlenecks must be reported, not attributed to the chatbot.
- Completion checking will be programmatic: answered, partial, or unanswered. No answer-quality rubric is planned.
- Generation uses the Responses API with structured outputs, `store=false`, no reasoning, an output cap, a timeout, and one provider retry. Retries can add usage; returned usage reflects the final successful response only and is not a complete billing ledger.
- Model errors, incomplete output, refusals, wrong scenario counts, and within-batch duplicate queries return explicit errors. There is no silent mock fallback.
- Provider calls are limited to three concurrent requests per application process by default. Requests waiting more than two seconds for a slot receive a busy response. This is not a distributed queue or production rate limiter.
- A missing key does not block exact repeats. Token usage is returned; dollar costs are not hardcoded because rates can change.

## Verify

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

Tests mock only the provider boundary and exercise API validation, generation, follow-up history, repeats without extra calls, configuration errors, refusal/incomplete output, duplicate queries, and usage reporting. A live Luna call requires a configured API key and model access and is not part of offline verification.

Official integration references:

- [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)
- [Structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses)
