# RAG AutoTuner

RAG AutoTuner is a LangGraph multi-agent system that tunes query-time RAG retrieval and reranking parameters against an isolated Dev set, verifies generalization on a blind Holdout set, and pauses for human approval before publishing `configs/tuned.yaml`.

## Architecture

The outer state machine runs deterministic baseline evaluation, partitions Dev failures by domain, dispatches two bounded specialist subgraphs in parallel, arbitrates parameter conflicts under latency and token guardrails, and evaluates 2 to 3 deduplicated candidates concurrently via LangGraph `Send`. Holdout evaluation runs once after the tuning loop stops.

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
    DECIDE -->|stop| HOLDOUT[eval_holdout<br/>only reader of holdout.jsonl]
    HOLDOUT --> REPORT[generate_report]
    REPORT --> HITL[human_approval<br/>interrupt + SqliteSaver]
    HITL -->|Command resume| PUB[publish_config]
    PUB --> END([END])
```

## Engineering guardrails

All LLM, embedding, and rerank calls live in `src/rag_engine/clients.py` behind OpenAI-compatible interfaces. Setting `MOCK_MODE=true` runs the full pipeline, subgraphs, CLI, and API deterministically offline at zero cost.

The workflow enforces four structural boundaries.

- Holdout isolation. Only `eval_holdout` in `src/graph/nodes.py` may read `data/eval_sets/holdout.jsonl`. `scripts/verify.sh` checks `src/graph/tools.py`, `src/graph/arbitrator.py`, `src/graph/subgraphs/`, and protected functions in `src/graph/nodes.py` with an AST scan on every verification run.
- Private specialist state. `SpecialistState` passes at most 8 compact `BadCaseSummary` records from one failure domain and omits parent history and Holdout paths.
- Partitioned read-only tools. `retrieval_specialist` can call only `inspect_doc_chunks` and `inspect_retrieval_scores`. `grounding_specialist` can call only `inspect_rerank_distribution` and `inspect_answer_grounding`.
- Bounded loops. Each specialist stops after at most 2 tool steps. The outer loop stops after at most 3 rounds or 1 consecutive round with composite score gain below `0.005`.

## Quick start

Prerequisites are Python 3.11 or newer, `uv`, and Bash for running `scripts/verify.sh`.

1. Install dependencies.

```bash
uv sync
```

2. Generate the 24 enterprise markdown documents, 30 Dev samples, and 15 Holdout samples.

```bash
uv run python scripts/seed_data.py
```

3. Run the verification gate (Ruff lint, Holdout isolation AST scan, and 36 offline pytest cases).

```bash
bash scripts/verify.sh
```

4. Run one end-to-end CLI tuning cycle in offline mock mode and auto-approve `configs/tuned.yaml`.

```bash
MOCK_MODE=true uv run python scripts/run_cli.py --auto-approve --thread-id demo-cli-001
```

This command writes `reports/demo-cli-001.md`, `reports/demo-cli-001.json`, and `configs/tuned.yaml`.

5. Start the FastAPI SSE server and open the single-file dashboard at `http://127.0.0.1:8000`.

```bash
MOCK_MODE=true uv run uvicorn src.api.main:app --reload
```

To run against real OpenAI-compatible endpoints, copy `.env.example` to `.env`, set `MOCK_MODE=false`, and fill `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `LLM_MODEL`, `EMBEDDING_MODEL`, `RERANK_BASE_URL`, `RERANK_API_KEY`, and `RERANK_MODEL`.

## Tunable parameter contract

`RAGConfig` in `src/schemas/config.py` validates every baseline and candidate configuration at runtime.

| Parameter | Type or range | Constraint |
| --- | --- | --- |
| `index_profile` | `"chunk_512"` or `"chunk_1024"` | Selects pre-built local Qdrant disk collection and BM25 index |
| `bm25_weight` | `0.0` to `1.0` | `bm25_weight + vector_weight == 1.0` |
| `vector_weight` | `0.0` to `1.0` | `bm25_weight + vector_weight == 1.0` |
| `recall_top_k` | `5` to `30` | Hybrid candidate pool before rerank |
| `rerank_top_k` | `1` to `10` | Must satisfy `rerank_top_k <= recall_top_k` |
| `rerank_threshold` | `0.0` to `1.0` | Drops chunks below cutoff and triggers conservative abstention when empty |
| `enable_query_rewrite` | `bool` | Expands technical acronyms at extra latency and token cost |
| `max_context_tokens` | `500` to `4000` | Bounds prompt context tokens sent to the generator |

`src/evaluator/scorer.py` flags `guardrail_violated=true` and applies composite score penalties if `p95_latency_ms > baseline * 1.5` or `avg_total_tokens > baseline * 1.4`.

## HTTP and SSE API

`src/api/main.py` exposes the following routes.

| Method and path | Behavior |
| --- | --- |
| `GET /` | Serves `web/index.html` |
| `GET /health` | Returns service status and active `mock_mode` flag |
| `POST /runs` | Launches a tuning run in the background and returns `thread_id`, `stream_url`, and `report_url` |
| `GET /runs/{thread_id}/stream` | Streams replayable Server-Sent Events (`run_started`, `node_progress`, `awaiting_approval`, `run_error`) |
| `GET /runs/{thread_id}/report` | Returns the comparison report as JSON (`?format=json`) or Markdown (`?format=markdown`) |
| `POST /runs/{thread_id}/approve` | Resumes the suspended LangGraph checkpoint with `{"approved": true|false, "reviewer": "..."}` |

## Offline benchmark (`MOCK_MODE=true`)

Measured on 24 seeded docs, 30 Dev queries, and 15 blind Holdout queries by running `MOCK_MODE=true uv run python scripts/run_cli.py --auto-approve --thread-id demo-cli-001`.

| Metric | Dev baseline | Dev best | Dev delta | Holdout baseline | Holdout best | Holdout delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Composite score | 0.7479 | 0.9844 | +0.2365 | 0.7397 | 0.9808 | +0.2411 |
| Recall@K | 0.9167 | 1.0000 | +0.0833 | 0.9167 | 1.0000 | +0.0833 |
| MRR | 0.9167 | 1.0000 | +0.0833 | 0.9167 | 1.0000 | +0.0833 |
| Faithfulness | 0.6595 | 0.9617 | +0.3022 | 0.6324 | 0.9490 | +0.3166 |
| Abstain accuracy | 0.4583 | 1.0000 | +0.5417 | 0.4583 | 1.0000 | +0.5417 |
| P95 latency (ms) | 91.55 | 116.52 | +27.3% | 91.55 | 115.41 | +26.1% |
| Avg total tokens | 584.7 | 568.1 | -2.8% | 647.8 | 494.3 | -23.7% |

Both Dev and Holdout finished with `guardrail_violated=false`. Real-API runs write their own comparison tables to `reports/{thread_id}.md`.

## Repository layout

```text
.env.example             # OpenAI-compatible API and MOCK_MODE environment template
AGENTS.md                # Engineering redlines and verification rules
configs/baseline.yaml    # Initial suboptimal RAG configuration
data/docs/               # 24 enterprise API reference and troubleshooting SOP markdown files
data/eval_sets/          # dev.jsonl (30 queries) and isolated holdout.jsonl (15 queries)
scripts/seed_data.py     # Deterministic corpus and dataset generator
scripts/run_cli.py       # CLI runner with SqliteSaver and HITL approval
scripts/verify.sh        # Ruff, Holdout isolation AST scan, and pytest gate
src/schemas/             # Pydantic v2 config, eval, report, and multi-agent schemas
src/rag_engine/          # clients.py, indexer.py (Qdrant + BM25), pipeline.py
src/evaluator/           # metrics.py, judge.py (async Semaphore), scorer.py, runner.py
src/graph/               # state.py, tools.py, subgraphs/, arbitrator.py, nodes.py, workflow.py
src/reporter/            # JSON and Markdown report renderer with multi-agent trace
src/api/main.py          # FastAPI SSE server and HITL approval endpoints
web/index.html           # Zero-build single-file observability and approval dashboard
tests/                   # 36 offline deterministic tests across 7 test modules
```
