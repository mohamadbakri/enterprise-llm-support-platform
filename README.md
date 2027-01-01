# Relay · Enterprise LLM support platform

[![Relay checks](https://github.com/mohamadbakri/enterprise-llm-support-platform/actions/workflows/verify.yml/badge.svg)](https://github.com/mohamadbakri/enterprise-llm-support-platform/actions/workflows/verify.yml)

**“Can I return order R-1042?”** Relay looks up the order for the signed-in customer, checks the return window and offers a human review. A question about shipping instead gets a citation to a shop policy. An invented quote, an unauthorized order or a request for a tool outside the allowlist is refused.

This is a local, AI-assisted portfolio project for a fictional bicycle shop. All three orders and eight policy sections are synthetic. No payment processor is connected. The sample credentials and simplified business rules are for a private development machine.

[Lab guide](GUIDE.md) · [Prompt versions](relay/prompts.json) · [Evaluation](benchmark.py) · [API tests](test_relay.py)

## Measured behavior

[View the 12 questions and all 24 outcomes](results.json). This local Ollama experiment used Qwen 2.5 (model digest prefix `845dbda0ea48`), temperature zero, a fixed seed, the same MiniLM index and an empty history for each turn. The larger Qwen model differs from the lightweight Compose default. Eight questions have one reference policy each. Four should be declined.

| Prompt | Correct policy | Correct abstentions | Overall | Reported tokens |
|---|---:|---:|---:|---:|
| v1 · concise, selected default | 7/8 | 4/4 | 11/12 | 2,413 |
| v2 · longer with example | 7/8 | 2/4 | 9/12 | 3,332 |

Both prompts declined the express delivery question despite the correct policy ranking first. The longer prompt also quoted a shipping policy when asked about delivery to Iceland. The quotation was genuine, but the policy only described delivery times. Choosing v1 avoided two unsupported answers and used 919 fewer tokens on these cases. The same small set informed prompt selection, so fresh questions are needed before generalizing. The results file records the final guarded outcome, not raw model predictions.

## Run the full stack

Install Docker with Compose v2. From this directory run

```sh
docker compose up -d
docker compose ps -a
```

First startup downloads the CPU dependencies, MiniLM embeddings model and a local Ollama model. Allow several GB of free disk space and time for model downloads. The one-shot prepare service exits after pulling Qwen. The console starts after the API initializes the index.

1. Open [Relay](http://localhost:8501) and enter **demo-rider** in Customer.
2. Ask “How long is standard delivery?” Check the SHIP-01 citation. Ask “Does that include weekends?” to exercise session memory.
3. Ask “Can I return R-1042?” Choose **Request a human review**. The model can only call read-only tools. The button is a separate authenticated write.
4. Switch to Reviewer, enter **demo-reviewer** and approve or decline the synthetic case. The decision is final for that case. No money is transferred.
5. Try R-1088 (outside the window) and R-2031 (another customer). A blocked call returns no order details.

Use [FastAPI docs](http://localhost:8000/docs) to inspect the endpoints. In PowerShell you can also run

```powershell
$headers = @{ Authorization = 'Bearer demo-rider' }
$body = @{ text = 'Where is R-1042?'; session = 'railway12345' } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/ask -Method Post -Headers $headers -Body $body -ContentType application/json
```

Stop with `docker compose down`. The database and downloaded models stay in named volumes. The internal database credentials are public demo values. Only the UI and API publish ports, both on loopback.

## What runs on each turn

```mermaid
flowchart LR
 A[Streamlit] --> B[FastAPI and Pydantic]
 B --> C{LangGraph}
 C -->|Policy| D[Redis context and MiniLM]
 D --> E[pgvector cosine search]
 E --> F[Ollama or OpenAI]
 F --> G[Validate source and exact quote]
 C -->|Order reference| H[Model tool call]
 H --> I[Check tool, ID and owner]
 I --> J[PostgreSQL order]
 B -->|Explicit review request| K[Pending case]
 K -->|Reviewer only| L[Approve or decline]
```

| Engineering concern | Implementation |
|---|---|
| LLM application development and orchestration | [Bounded LangGraph flow](relay/agent.py) with asyncio and separate policy and tool paths |
| Prompt engineering and function calling | [Versioned prompts](relay/prompts.json), [OpenAI and Ollama adapters](relay/provider.py) and typed arguments |
| Embeddings, vector search and RAG | [Sentence Transformers and pgvector](relay/search.py), exact cosine ranking, source IDs and extractive answers |
| Guardrails and human review | [Input and output contracts](relay/contracts.py), [role checks](relay/api.py) and [conditional SQL writes](relay/store.py) |
| Memory and cost control | Three recent policy turns, a five-minute scoped Redis result cache, bounded output and reported token usage |
| LLM evaluation | [Ragas ID-based recall and paired prompt evaluation](benchmark.py) measuring source selection and abstention separately |
| Observability | Optional Langfuse metadata spans with status, latency, prompt version and token usage |
| Delivery | [Docker Compose](compose.yaml) and [GitHub Actions](.github/workflows/verify.yml) for checks and manual image publication |

## Models and privacy

The default is Ollama with qwen2.5:1.5b. For the larger model used in local testing, set MODEL=qwen2.5:latest in .env. Models vary in tool support and copy accuracy. A provider error returns 503. There is no silent switch to a paid provider.

Copy .env.example to .env only for customization. For hosted inference set PROVIDER=openai, MODEL=gpt-4.1-mini and OPENAI_API_KEY. This sends question text, relevant policy context or order references to the configured provider and may incur costs. Use synthetic data only. Keep secret values local. Set all three LANGFUSE variables to enable optional tracing to your own project. The application attaches operational metadata only. Restart with `docker compose up -d` after environment changes. Rebuild after source changes with `docker compose up -d --build`.

## Verification and experiments

With Python 3.12 and uv in a clean checkout

```sh
uv sync --locked --extra checks
uv run --no-sync pytest -q
uv run --no-sync python benchmark.py
docker compose run --rm --no-deps api python integration.py
```

The last command needs the running Compose database and Redis. A host-side benchmark uses in-memory cosine search unless DATABASE_URL is set. The first embedding run downloads a pinned MiniLM revision. The eight answerable examples each have one reference policy. The four unsupported examples exercise abstention only during a live run. CI requires at least seven of the eight reference IDs in the top three. This is a small regression set, not an estimate of customer support accuracy.

For the paired live run, start a local Ollama server and pull the chosen model. In PowerShell run

```powershell
$env:PROVIDER = 'ollama'
$env:MODEL = 'qwen2.5:latest'
uv run --no-sync python benchmark.py --live --out run.json
```

Each prompt gets the same retrieval results and fresh history. A supported case must return the expected ID and pass exact-quote verification. An unsupported case must abstain. Invalid tool or model output never earns a correct abstention. See [the lab guide](GUIDE.md) for a step-by-step experiment and debugging exercises.

A push to main or a pull request runs checks. Running the workflow manually on main also publishes the tested image to GHCR tagged with the commit SHA. No cloud deployment runs on push.

## Limits

An authentic quotation may still answer the wrong question. The pattern filter catches a small set of sensitive inputs and instruction overrides. It is not a general safety classifier. A missing or unavailable model can leave the UI waiting for a timeout. Demo bearer tokens are shared, order ages are frozen and reviewer decisions assume an external condition check. For real customers, add individual authentication, rate limits, least-privilege database users, audited decisions, retention policies, broader evaluation and independent security review.
