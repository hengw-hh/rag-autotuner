# AGENTS.md — RAG AutoTuner Engineering Guardrails

## 1. Tech Stack & Execution
- Python 3.11+ managed via `uv` (`uv run ...`).
- Core stack: LangGraph, Pydantic v2, Qdrant (local disk mode), `rank_bm25`, FastAPI, `pytest`, `ruff`.
- MVP scope: focus strictly on query-time hot parameter tuning + pre-built dual chunk index switching (`chunk_512` / `chunk_1024`). Do NOT introduce Docker clusters, Redis, or heavy frontend build toolchains.

## 2. Model Decoupling & Offline Determinism
- All LLM, Embedding, and Rerank calls MUST live inside `src/rag_engine/clients.py` behind OpenAI-compatible interfaces configured via environment variables.
- `MOCK_MODE=true` MUST be supported end-to-end so all unit tests, multi-agent subgraphs, CLI runs, and API flows run deterministically offline at zero cost.

## 3. Holdout Blind-Set Isolation (Hard Redline)
- `data/eval_sets/holdout.jsonl` and Holdout metrics/samples may ONLY be read and evaluated inside the final `eval_holdout` stage after all tuning rounds finish.
- `triage_bad_cases`, `retrieval_specialist`, `grounding_specialist`, `src/graph/tools.py`, and `budget_arbitrator` MUST NEVER load, reference, or receive Holdout data.
- Holdout isolation is enforced statically in `scripts/verify.sh` and verified by automated tests.

## 4. Multi-Agent Bounded Autonomy
- Specialist subgraphs use private `SpecialistState` receiving at most 8 bad-case summaries in their own failure domain; never pass full parent state or full historical logs.
- Specialist tool sets are strictly partitioned and read-only (`inspect_doc_chunks` / `inspect_retrieval_scores` for Retrieval Specialist; `inspect_rerank_distribution` / `inspect_answer_grounding` for Grounding Specialist).
- Each specialist enforces `max_tool_steps = 2` and converges immediately when the cap is reached.
- Outer optimization loop enforces `max_rounds = 3` and stops early if best score improvement `delta < 0.005` for 1 consecutive round.

## 5. Deterministic Verification Gate
- Every milestone MUST pass `bash scripts/verify.sh [target_tests]` before moving forward.
- Never weaken assertions, skip failing tests, or relax schema bounds to make checks pass.

## 6. Release, PR, and Documentation Discipline
- Develop and verify changes locally first, then present results for user review before pushing to GitHub or any remote.
- Every commit and PR MUST include clear change details; any new feature or major architectural change MUST update `README.md` in the same change.

## 7. Secret & Privacy Leak Redline
- NEVER commit or push real API keys, tokens, private keys, `.env` files, or local machine user paths (`C:\Users\<user>`, `/Users/<user>`, `/home/<user>`).
- `scripts/verify.sh` enforces static secret and privacy scanning across all tracked and non-ignored files on every verification run.
