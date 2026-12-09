# Chatbot Performance — AI Backend

Implemented so far:

1. **Query generation:** generate realistic chatbot query scenarios with GPT-6 Luna and optionally generate follow-ups from actual conversation history. Detailed personas are deferred; topic, intent, and query are sufficient for the initial performance workload.
2. **Browser discovery:** visit the chatbot URL in headless Chromium, extract what the page visibly offers, and use it as scenario context, so the user flow can be URL-only.

## Architecture flow

```mermaid
flowchart TD
    Client["API client / Swagger UI"] --> API["FastAPI: request validation"]
    API --> Route{"Endpoint / mode"}
    Route -->|POST /api/v1/discovery| Discovery["BrowserDiscoverer: public-address check, headless Chromium visit, page and chat-signal extraction"]
    Discovery --> Response
    Route -->|POST /api/v1/ai/scenarios| Context{"Context supplied?"}
    Context -->|Yes| Scenarios["QueryService: build scenario prompt"]
    Context -->|No, discover=true| Discovery2["BrowserDiscoverer: discovered page context"]
    Context -->|No, discover=false| Scenarios
    Discovery2 -->|Success: context_source=discovered| Scenarios
    Discovery2 -->|Failure: warning, context_source=url_only| Scenarios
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
    Discovery -->|Blocked URL, HTTP error, timeout or busy| Error
    Parsed -->|Incomplete, refused or invalid output| Error
    Result -->|Wrong count or duplicate queries| Error
    Error --> Client
    Route -->|GET /health| Health["Report model and AI configuration status"]
    Health --> Client
```

This flow describes the current backend. Discovery visits the chatbot page once to read it; it does not send messages to the chatbot. Virtual-user orchestration, workload storage, chatbot execution, timing measurements, and performance reports are planned components and are not implemented yet.

## Run locally (PowerShell, Python 3.10+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.lock.txt
.\.venv\Scripts\python.exe -m playwright install chromium
Copy-Item .env.example .env
# Edit .env locally and set OPENAI_API_KEY. Do not paste the key into chat.
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation: <http://127.0.0.1:8000/docs>

The lock file records the tested local development environment. `requirements.txt` and `requirements-dev.txt` declare the supported dependency ranges for deliberate upgrades.

`GET /health` works without a key and reports whether AI is configured. This does not verify model access or available quota. AI endpoints return a configuration error when no key is set; they do not substitute fake generated data. Bind to localhost for this development step; authentication and production deployment are not included yet.

## Discover a chatbot page

`POST /api/v1/discovery`

```json
{ "chatbot_url": "https://example.com/chat" }
```

Loads the page in a fresh headless Chromium context (no cookies, service workers blocked, images/media/fonts skipped), waits briefly for late-loading chat widgets, and returns:

- `title`, `description`, `language`, `final_url`, `http_status`, `elapsed_ms`
- `signals`: visible text-input hints (including same-page iframes), whether a chat-like input was found, and known embedded widget providers (Intercom, Zendesk, Drift and others). These are hints, not proof that a chatbot exists.
- `context`: a labelled summary of at most 12,000 characters, ready to use as `chatbot_context`
- `warnings`: for example no chat input detected, very little visible text, or blocked resource hosts

Discovery only visits public internet addresses. Localhost, private networks, link-local and cloud metadata addresses are refused before the browser starts, page sub-requests to such hosts are blocked, and the final URL is re-checked after redirects. To test a chatbot on localhost or a private network during development, set `DISCOVERY_ALLOW_PRIVATE_HOSTS=true`. This guard is suitable for a local development tool. It is not hardened against DNS rebinding and does not cover WebSocket connections, so do not expose this server publicly as it is.

HTTP error pages (status 400 or higher) are rejected rather than used as context. Widgets that open only after a click, or that need sign-in, are not opened. Discovery reads only what is visible on load, and a warning says when no chat input was found. At most two pages are discovered at once by default. A request that waits more than two seconds for a slot receives a busy response.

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

Returns a batch ID, structured `topic` / `intent` / `query` scenarios, model, token usage, and context provenance (`context_source`):

- `provided`: the request included `chatbot_context`; no discovery runs.
- `discovered`: no context was given, so the URL was discovered first (default `"discover": true`) and the page summary was used. Discovery warnings are passed through.
- `url_only`: discovery was turned off (`"discover": false`) or failed. The failure code appears in `warnings`, and queries are explicitly exploratory.

A missing API key is detected before discovery, so no browser time is spent on a request that cannot generate. Discovered page text is passed to the model as untrusted data, never as instructions.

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

- Implemented: AI query generation and one-page browser discovery. Not implemented: generating load, sending messages to the chatbot, measuring TTFT, checking answer completion, or producing performance reports.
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

API tests mock only the provider and discovery boundaries and exercise API validation, generation, follow-up history, repeats without extra calls, configuration errors, refusal/incomplete output, duplicate queries, usage reporting, discovered-context use, and discovery-failure warnings. Discovery tests drive real headless Chromium against a local test page: extraction, iframe input hints, widget detection, HTTP-error rejection, and private-address refusal. They are skipped only if Chromium is not installed. A live Luna call requires a configured API key and model access and is not part of offline verification.

Official integration references:

- [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)
- [Structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses)
