# RAG AutoTuner

RAG AutoTuner is a pluggable LangGraph multi-agent system that diagnoses RAG retrieval and grounding failures on an isolated Dev set, enforces latency and token guardrails, verifies generalization on a blind Holdout set, and applies approved configurations back to the target RAG.

It supports three target types from one dashboard (`http://127.0.0.1:8000`) and one state machine: the built-in Qdrant and BM25 engine, any local SQLite FTS5 and embedding store (such as Saul), and any external HTTP RAG service.

## Architecture

The outer state machine evaluates a baseline, triages Dev failures by domain, runs two bounded specialist subgraphs in parallel, arbitrates parameter conflicts under cost guardrails, and evaluates 2 to 3 deduplicated candidates concurrently via LangGraph `Send`. Holdout evaluation runs once after the tuning loop stops.

```mermaid
flowchart TD
    START([START]) --> BASE[eval_baseline]
    BASE --> TRIAGE[triage_bad_cases]

    TRIAGE --> RET[retrieval_specialist<br/>TERM_MISS, CHUNK_SPLIT<br/>max_tool_steps = 2]
    TRIAGE --> GRD[grounding_specialist<br/>RANKING_NOISE, HALLUCINATION_OR_ABSTAIN_FAIL<br/>max_tool_steps = 2]

    RET --> ARB[budget_arbitrator<br/>conflict resolution and history dedup]
    GRD --> ARB

    ARB -->|Send parallel fan-out| EXP[run_experiment]
    EXP --> DECIDE[decide_next<br/>max_rounds = 3, min_delta = 0.005]

    DECIDE -->|continue| TRIAGE
    DECIDE -->|stop| HOLDOUT[eval_holdout<br/>only reader of holdout split]
    HOLDOUT --> REPORT[generate_report]
    REPORT --> HITL[human_approval<br/>interrupt + SqliteSaver]
    HITL -->|Command resume| PUB[publish_config<br/>YAML, JSON, JS patch with .bak, or HTTP webhook]
    PUB --> END([END])
```

## Engineering guardrails

All LLM, embedding, and rerank calls live in `src/rag_engine/clients.py` behind OpenAI-compatible interfaces. Setting `MOCK_MODE=true` runs every test, subgraph, CLI command, and API route deterministically offline at zero cost. Setting `MOCK_MODE=false` activates real JSON-mode LLM reasoning in both specialist subgraphs and the budget arbitrator, with strict parameter-ownership sanitization, bounds clamping, and automatic fallback on API failure.

The workflow enforces four structural boundaries.

- Holdout isolation and independent Blind Examiner sourcing. Only `eval_holdout` may read or generate Holdout samples after all tuning rounds finish. `scripts/verify.sh` scans `src/graph/tools.py`, `src/graph/arbitrator.py`, `src/graph/subgraphs/`, `src/targets/param_space.py`, and protected sync/async functions (`FunctionDef` and `AsyncFunctionDef`) across `src/graph/nodes.py`, `src/targets/external_workflow.py`, `src/targets/sqlite_hybrid.py`, and `src/targets/http_rag.py` via Python AST on every verification run. Three Holdout modes are supported via `holdout_mode` (`POST /runs`, `--holdout-mode` in CLI, or dashboard selector): `llm_corpus` (corpus-grounded blind exam from local markdown docs with head/middle/tail sliding-window excerpts, deterministic stratified equidistant SQLite `documents` sampling, or optional SSRF-guarded `corpus_url` on `http_rag` targets, falling back to `llm_adversarial` when no corpus is exposed), `llm_adversarial` (black-box adversarial reformulations and in-domain hard-negative unanswerable queries featuring fabricated domain error codes and out-of-bounds versions), and `user_provided` (static golden `holdout.jsonl`). Set `EXAMINER_LLM_MODEL` to run an independent examiner model decoupled from `LLM_MODEL`; generated exams are persisted to `reports/{thread_id}.holdout.jsonl` with SHA-256 provenance (`holdout_provenance`) in JSON and Markdown reports. In `web/index.html`, per-question Holdout traces are collapsed by default behind an explicit confirmation switch so reviewers inspect aggregate metrics and `holdout_significance` confidence intervals without cross-round adaptive overfitting.
- Private specialist state. `SpecialistState` passes at most 8 compact `BadCaseSummary` records from one failure domain and excludes parent history and Holdout paths.
- Partitioned read-only tools. `retrieval_specialist` can call only `inspect_doc_chunks` and `inspect_retrieval_scores`. `grounding_specialist` can call only `inspect_rerank_distribution` and `inspect_answer_grounding`.
- Bounded loops and real-time budget circuit breaker. Each specialist stops after at most 2 tool steps. The outer loop stops after at most 3 rounds, after 1 consecutive round with composite score gain below `0.005`, or immediately when an optional hard `max_budget_usd` / `max_total_tokens` cap is reached via pre-call `UsageTracker.before_call` (`BudgetExceededException`) before every model invocation.
- Evaluation rigor and generalization guard. Built-in and external target evaluations compute real `NDCG@K` alongside Recall@K, MRR, Faithfulness, and Abstain Accuracy, with optional configurable `ndcg_weight` in `score_metrics`. Reports include deterministic paired bootstrap 95% confidence intervals, two-sided sign-flip p-values, Holm-Bonferroni multiple-testing correction (`adjusted_p_value` over `num_candidates`) requiring both CI and p-value agreement on Dev (`dev_significance`), paired Holdout significance (`holdout_significance`), and a Dev-vs-Holdout overfitting diagnostic (`generalization_check`).
- Hybrid fusion search space (`weighted` and `rrf`) and built-in engine upgrades. `RAGConfig` supports both linear weighted score fusion (`fusion_strategy="weighted"`) and scale-invariant Reciprocal Rank Fusion (`fusion_strategy="rrf"`, `rrf_k` in `10..200`, normalized to `[0.0, 1.0]`). The built-in engine supports CJK bigram + English/code BM25 tokenization, saturated BM25 normalization (`score / (score + k)`), heading/table-preserving `split_markdown` with independent `chunk_size` and `prepend_title` options, `max_tokens` generation guardrails, structured/multi-form abstention recognition, and signal-driven `CHUNK_SPLIT` classification. `budget_arbitrator` dynamically calibrates latency/token projections from measured baseline P95/tokens and injects historical `round_summaries` / `tested_configs` into LLM arbitration prompts.
- Schema-driven dynamic `param_space` and dual-track reporting. External `http_rag` targets can declare an arbitrary custom parameter space either inline (`settings.param_space`) or via a dynamic `GET` schema endpoint (`settings.schema_url`), supporting `int`, `float`, `bool`, and `enum` specs, `min_value`/`max_value`/`step` bounds, `sum_constraints`, domain ownership (`retrieval` / `grounding` / `general`), and `hot_applicable` flags. Non-`ParamSpace` external workflows also sanitize and consume LLM specialist `proposed_changes` directly in candidate arbitration. Every external target report separates **Track 1: `hot_apply_track`** from **Track 2: `engineering_advice_track`**.
- Production resilience. `ModelClients` enforces explicit timeouts (`OPENAI_TIMEOUT_SEC`) and `tenacity` exponential backoff retries (`API_MAX_RETRIES`) on transient 429, 5xx, timeout, and connection errors while failing fast on 400/401/403/404. `HttpRagTarget` reuses a persistent `httpx.Client` connection pool with `tenacity` retries, pre-send SSRF validation, `follow_redirects=False`, and explicit `close()` cleanup. `EvaluationRunner` enforces a process-wide global concurrency semaphore (`EVAL_CONCURRENCY`) across parallel `Send` branches. `RunManager` executes runs inside a bounded `ThreadPoolExecutor` (`RUN_MAX_WORKERS`) with cooperative per-run `cancel_event` cancellation (`POST /runs/{thread_id}/cancel`) and `RunStore` SQLite persistence.
- Enterprise security & persistent audit trail. `src/api/security.py` validates external `http_rag` target URLs against SSRF (blocking non-HTTP schemes, cloud metadata endpoints such as `169.254.169.254` and `metadata.google.internal`, link-local/unspecified ranges, and optionally loopback/RFC1918 private ranges when `ALLOW_LOCAL_TARGET_URLS=false`). Mutating API routes (`POST /targets`, `DELETE /targets/{target_id}`, `POST /runs`, `POST /runs/{thread_id}/approve`) support optional `API_AUTH_TOKEN` enforcement via `Authorization: Bearer <token>` or `X-API-Key`. Webhook applies support HMAC-SHA256 signing (`X-AutoTuner-Timestamp` and `X-AutoTuner-Signature: sha256=<hex>`) using per-target `webhook_secret` or `WEBHOOK_SIGNING_SECRET`. All target registrations/deletions and HITL approvals/rejections are recorded in SQLite (`autotuner_audit_logs`) and exposed via `GET /audit-logs`.

## Quick start

Prerequisites are Python 3.11 or newer, `uv`, and Bash for running `scripts/verify.sh`.

1. Install dependencies.

```bash
uv sync
```

2. Seed the built-in corpus (24 enterprise API and SOP docs, 30 Dev queries, and 15 Holdout queries).

```bash
uv run python scripts/seed_data.py
```

3. Run the deterministic verification gate (Ruff lint, Holdout isolation AST scan, secret/privacy scan, and offline pytest suite; also enforced automatically by `.github/workflows/ci.yml` on push to `main` and pull requests).

```bash
bash scripts/verify.sh
```

4. Run one end-to-end CLI tuning cycle and auto-approve `configs/tuned.yaml` (optionally pass `--holdout-mode {user_provided,llm_corpus,llm_adversarial}`, `--max-budget-usd`, or `--max-total-tokens`).

```bash
MOCK_MODE=true uv run python scripts/run_cli.py --auto-approve --thread-id demo-cli-001
```

5. Start the FastAPI SSE server and open `http://127.0.0.1:8000`.

```bash
MOCK_MODE=true uv run uvicorn src.api.main:app --reload
```

6. Run the reproducible weighted vs RRF benchmark harness (`baseline_weighted`, `tuned_weighted`, `tuned_rrf`) on Dev and blind Holdout:

```bash
# Offline deterministic benchmark (zero cost)
uv run python scripts/benchmark_live.py --mock --output-json reports/bench.json --output-md reports/bench.md

# Live benchmark against .env OpenAI-compatible or local Ollama endpoints
uv run python scripts/benchmark_live.py --live --output-json reports/bench_live.json --output-md reports/bench_live.md
```

7. Build and run the single-container production Docker image:

```bash
docker build -t rag-autotuner .
docker run --rm -p 8000:8000 -e MOCK_MODE=true rag-autotuner
```

Pass `--env-file .env -e MOCK_MODE=false` to run the container against live OpenAI-compatible or Ollama endpoints.

To enable real OpenAI-compatible or local Ollama models, copy `.env.example` to `.env`, set `MOCK_MODE=false`, and configure `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `LLM_MODEL`, optional `EXAMINER_LLM_MODEL` (defaults to `LLM_MODEL`), `EMBEDDING_MODEL`, `RERANK_BASE_URL`, `RERANK_API_KEY`, and `RERANK_MODEL`. Optionally configure `API_AUTH_TOKEN`, `ALLOW_LOCAL_TARGET_URLS`, and `WEBHOOK_SIGNING_SECRET` for production API auth, SSRF lockdown, and signed apply webhooks.

## Plugging in an external RAG target

Open `http://127.0.0.1:8000` and click **+ 接入新 RAG 目标**, or call `POST /targets`. Every registered target runs the same LangGraph multi-agent workflow, Blind Holdout split, live query comparator, and HITL auto-apply flow.

### Option 1: Generic HTTP RAG (`http_rag`)

Expose a query endpoint accepting `{query, config}` and returning retrieved hits (plus an optional `answer` to trigger end-to-end `FaithfulnessJudge` evaluation).

Request sent by RAG AutoTuner:

```json
{
  "query": "ERR_GW_4291 remediation",
  "config": {
    "top_k": 3,
    "min_score": 0.45,
    "min_vector_score": 0.45,
    "vector_weight": 0.7,
    "text_weight": 0.3,
    "max_chunks_per_entity": 1,
    "fts_rescue_min_vector": 0.4
  }
}
```

Expected response:

```json
{
  "hits": [
    {
      "doc_id": "doc_gateway_errors",
      "title": "API Gateway Error Code Reference",
      "content": "ERR_GW_4291 occurs when token bucket burst exceeds 200 req/s.",
      "score": 0.86,
      "vector_score": 0.81,
      "text_score": 0.92
    }
  ],
  "answer": "Optional generated answer for end-to-end faithfulness judging.",
  "abstained": false,
  "latency_ms": 28.4
}
```

Optionally expose `apply_url` to receive `{target_id, thread_id, reviewer, applied_at, config}` over HTTP POST upon approval, optionally expose `corpus_url` (`GET /rag/corpus` returning `{"documents": [{"doc_id", "title", "content"}]}` — validated by the SSRF URL guard) to enable corpus-grounded `llm_corpus` Blind Examiner Holdout generation, and optionally declare a custom parameter space via `schema_url` (`GET /rag/schema` returning `{"params": [...], "sum_constraints": [...]}` or `{"param_space": {...}}`) or inline `param_space` in `settings` so AutoTuner tunes arbitrary target-specific hot parameters while routing `hot_applicable: false` parameters (like `chunk_size`) to `engineering_advice_track`. When `webhook_secret` (in target settings) or `WEBHOOK_SIGNING_SECRET` is configured, each webhook POST includes `X-AutoTuner-Timestamp` and `X-AutoTuner-Signature: sha256=<hmac-sha256(f"{ts}.".encode() + raw_body)>` over the exact serialized request body. Register the target with `POST /targets`:

```bash
curl -X POST http://127.0.0.1:8000/targets \
  -H "Content-Type: application/json" \
  -d '{
    "target_id": "team-prod-rag",
    "name": "Team Production RAG",
    "kind": "http_rag",
    "settings": {
      "query_url": "http://127.0.0.1:9000/rag/query",
      "apply_url": "http://127.0.0.1:9000/rag/config",
      "schema_url": "http://127.0.0.1:9000/rag/schema",
      "corpus_url": "http://127.0.0.1:9000/rag/corpus",
      "health_url": "http://127.0.0.1:9000/health",
      "dataset_path": "/path/to/eval.jsonl"
    }
  }'
```

### Option 2: Local SQLite hybrid RAG (`sqlite_hybrid`)

Connect any read-only SQLite FTS5 and Float32 vector database (such as local Saul, auto-discovered from `SAUL_HOME` or `%LOCALAPPDATA%\SaulGoodman\saul-home.txt`) by providing `db_path`, `dataset_path`, `embedding_base_url`, and `embedding_model`. Set `generate_answers: true` to enable end-to-end answer generation and `FaithfulnessJudge` scoring. Approval writes `configs/targets/{target_id}.tuned.json` or patches `js_source_path` with an automatic `.bak` backup.

### Option 3: Built-in Qdrant and BM25 engine (`builtin_qdrant`)

Place markdown documents in `data/docs/*.md`, place evaluation sets in `data/eval_sets/dev.jsonl` and `data/eval_sets/holdout.jsonl`, configure `.env`, and run `scripts/run_cli.py` or the dashboard. Approval publishes `configs/tuned.yaml`.

## HTTP and SSE API

`src/api/main.py` exposes the following routes.

| Method and path | Behavior |
| --- | --- |
| `GET /` | Serves the unified single-file dashboard `web/index.html` |
| `GET /health` | Returns service status, `mock_mode`, and registered target count |
| `GET /targets` | Lists all registered targets with live health metadata |
| `POST /targets` | Registers a custom `sqlite_hybrid` or `http_rag` target |
| `DELETE /targets/{target_id}` | Removes a custom registered target |
| `GET /targets/{target_id}/health` | Inspects corpus counts, embedding model, and endpoint reachability |
| `POST /targets/{target_id}/query` | Compares Baseline vs Tuned retrieval live on one query |
| `GET /runs` | Lists persisted historical and awaiting-approval runs from SQLite (`?limit=50&target_id=...`) |
| `POST /runs` | Starts a LangGraph multi-agent run for `target_id` (supports `holdout_mode`: `user_provided` / `llm_corpus` / `llm_adversarial`, plus optional `max_budget_usd` and `max_total_tokens`) and returns `thread_id` |
| `GET /runs/compare` | Compares two persisted runs (`?base=<id>&cand=<id>`) across Dev/Holdout metric deltas (including NDCG@K), tuned parameter diffs, and token/cost usage deltas |
| `GET /runs/{thread_id}/stream` | Streams replayable Server-Sent Events (`run_started`, `node_progress`, `awaiting_approval`, `run_error`) |
| `GET /runs/{thread_id}/report` | Returns the report, extras, and full API/token `usage` billing breakdown as JSON (`?format=json`) or Markdown (`?format=markdown`), recovering across restarts |
| `POST /runs/{thread_id}/approve` | Resumes `interrupt()` from `SqliteSaver` (even after a server restart) and auto-applies (`config_file`, `patch_source`, or `webhook`) or rolls back (protected by `API_AUTH_TOKEN` when set) |
| `POST /runs/{thread_id}/cancel` | Cooperatively cancels a queued, running, or awaiting-approval run via its per-run `cancel_event` and records an audit event (protected by `API_AUTH_TOKEN` when set) |
| `GET /audit-logs` | Lists persisted SQLite audit trail events (`target_registered`, `target_deleted`, `run_approved`, `run_rejected`) filtered by optional `limit`, `thread_id`, and `target_id` |

## API and token usage telemetry

`src/rag_engine/usage.py` attaches a thread-safe `UsageTracker` per `thread_id` via `contextvars`. Every review run automatically records call counts, input/output tokens, token share percentages, and reference USD/CNY estimates across `rag_generation`, `faithfulness_judge`, `multi_agent_reasoning`, `query_rewrite`, `embedding`, `rerank`, `external_http_query`, and `holdout_examiner`. Optional `max_budget_usd` and `max_total_tokens` caps (via API request, CLI flags, dashboard inputs, or `.env`) trigger a circuit breaker in `decide_next` to halt further rounds and proceed straight to blind Holdout evaluation and reporting. The breakdown renders directly inside the dashboard card (`本次审查 API 与 Token 消耗账单`) and in Markdown/JSON reports (`reports/{thread_id}.md` and `.json`). In `MOCK_MODE=true` or local Ollama mode, `actual_cost_usd` is reported as `$0.00` alongside reference cloud cost estimates.

## Measured benchmarks

### Built-in Enterprise RAG (`MOCK_MODE=true`)

Measured on 24 seeded docs, 30 Dev queries, and 15 blind Holdout queries via `MOCK_MODE=true uv run python scripts/run_cli.py --auto-approve --thread-id demo-cli-001`.

| Metric | Dev baseline | Dev best | Dev delta | Holdout baseline | Holdout best | Holdout delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Composite score | 0.7479 | 0.9844 | +0.2365 | 0.7397 | 0.9808 | +0.2411 |
| Recall@K | 0.9167 | 1.0000 | +0.0833 | 0.9167 | 1.0000 | +0.0833 |
| MRR | 0.9167 | 1.0000 | +0.0833 | 0.9167 | 1.0000 | +0.0833 |
| Faithfulness | 0.6595 | 0.9617 | +0.3022 | 0.6324 | 0.9490 | +0.3166 |
| Abstain accuracy | 0.4583 | 1.0000 | +0.5417 | 0.4583 | 1.0000 | +0.5417 |
| P95 latency (ms) | 91.55 | 116.52 | +27.3% | 91.55 | 115.41 | +26.1% |
| Avg total tokens | 584.7 | 568.1 | -2.8% | 647.8 | 494.3 | -23.7% |

### Local Saul SQLite Hybrid RAG (real `saul-rag.sqlite` + Ollama `bge-m3`)

Measured on 381 indexed documents and 40 queries (26 Dev and 14 blind Holdout) through the unified `saul-local` target.

| Strategy | Dev composite | Dev hit rate | Dev term coverage | Holdout hit rate | Holdout term coverage | False positive rate | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`topK=2, minVec=0.47`) | 0.9512 | 95.0% | 91.2% | 100.0% | 95.0% | 0.0% | 7.5 ms |
| Tuned (`topK=3, minVec=0.45, FTS rescue=0.40, entityCap=1`) | 0.9855 | 100.0% | 98.8% | 100.0% | 95.0% | 0.0% | 5.9 ms |

## Repository layout

```text
.dockerignore            # Excludes .git, .venv, .env, caches, runtime SQLite/Qdrant data, and tests from image builds
.env.example             # OpenAI-compatible API, timeout/retry, budget cap, and MOCK_MODE template
.github/workflows/ci.yml # GitHub Actions CI running the 4-stage verify.sh gate
AGENTS.md                # Engineering redlines and verification rules
Dockerfile               # Single-container uv + Python 3.12 production image with non-root user and /health check
configs/baseline.yaml    # Initial baseline configuration for built-in Qdrant engine
data/docs/               # 24 enterprise API reference and troubleshooting SOP markdown files
data/eval_sets/          # dev.jsonl (30 queries) and isolated holdout.jsonl (15 queries)
scripts/benchmark_live.py # Side-by-side baseline_weighted vs tuned_weighted vs tuned_rrf benchmark CLI (--mock / --live)
scripts/seed_data.py     # Deterministic corpus and dataset generator
scripts/run_cli.py       # CLI runner with SqliteSaver, budget caps, and HITL approval
scripts/verify.sh        # Ruff, Holdout isolation AST scan, secret/privacy scan, and pytest gate
src/schemas/             # Pydantic v2 config (incl. fusion_strategy & rrf_k), eval, report, and multi-agent schemas
src/rag_engine/          # clients.py (tenacity retry/timeout), usage.py (billing & budget cap), indexer.py, pipeline.py
src/evaluator/           # metrics.py (Recall/MRR/NDCG@K), statistics.py (bootstrap CI & overfit guard), holdout_generator.py (Blind Examiner), judge.py, scorer.py, runner.py
src/graph/               # state.py, tools.py, subgraphs/, arbitrator.py, nodes.py, workflow.py
src/targets/             # Pluggable BuiltIn, SqliteHybrid, HttpRag adapters, dynamic ParamSpace, registry, external workflow
src/reporter/            # JSON and Markdown report renderer with statistical rigor and multi-agent trace
src/api/                 # main.py (FastAPI SSE, HITL, /runs/compare, /audit-logs), security.py (SSRF/HMAC/auth), run_store.py (SQLite runs & audit logs)
web/index.html           # Zero-build single-file dashboard with dual-track reports, schema registration, rigor badges, history recovery, cross-run diff, and audit trail
tests/                   # 77 offline deterministic tests across 15 test modules
```
