"""Budget Arbitrator: resolves multi-agent conflicts under guardrails and deduplicates configs."""

from __future__ import annotations

import json
from typing import Any, Literal

from src.evaluator.scorer import GuardrailThresholds
from src.rag_engine.clients import ModelClients
from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics
from src.schemas.multi_agent import (
    ArbitrationResult,
    CandidatePlan,
    ConflictResolution,
    SpecialistProposal,
)


def _raw_latency_model_ms(cfg: RAGConfig) -> float:
    """Relative structural latency model used for baseline-calibrated P95 projection."""
    return (
        45.0
        + (cfg.recall_top_k * 3.5)
        + (cfg.rerank_top_k * 4.0)
        + (14.0 if cfg.index_profile == "chunk_1024" else 0.0)
        + (62.0 if cfg.enable_query_rewrite else 0.0)
        + (min(cfg.max_context_tokens, cfg.rerank_top_k * 260) * 0.015)
    )


def _estimate_latency_ms(
    cfg: RAGConfig,
    *,
    reference_cfg: RAGConfig | None = None,
    reference_metrics: EvalMetrics | None = None,
) -> float:
    """Estimate P95 latency calibrated against real measured baseline/current P95."""
    cand_raw = _raw_latency_model_ms(cfg)
    if (
        reference_cfg is not None
        and reference_metrics is not None
        and reference_metrics.p95_latency_ms > 0
    ):
        ref_raw = max(1.0, _raw_latency_model_ms(reference_cfg))
        scale = float(reference_metrics.p95_latency_ms) / ref_raw
        return round(cand_raw * scale, 2)
    return cand_raw


def _raw_tokens_model(cfg: RAGConfig) -> float:
    """Relative structural token model used for baseline-calibrated token projection."""
    chunk_tokens = 240 if cfg.index_profile == "chunk_1024" else 135
    context_tokens = min(cfg.max_context_tokens, cfg.rerank_top_k * chunk_tokens)
    rewrite_tokens = 65 if cfg.enable_query_rewrite else 0
    return 140.0 + context_tokens + rewrite_tokens


def _estimate_tokens(
    cfg: RAGConfig,
    *,
    reference_cfg: RAGConfig | None = None,
    reference_metrics: EvalMetrics | None = None,
) -> float:
    """Estimate average total tokens calibrated against real measured baseline/current tokens."""
    cand_raw = _raw_tokens_model(cfg)
    if (
        reference_cfg is not None
        and reference_metrics is not None
        and reference_metrics.avg_total_tokens > 0
    ):
        ref_raw = max(1.0, _raw_tokens_model(reference_cfg))
        scale = float(reference_metrics.avg_total_tokens) / ref_raw
        return round(cand_raw * scale, 2)
    return cand_raw


def _sanitize_config_dict(raw: dict[str, Any]) -> RAGConfig:
    """Clamp and align weights/top-k bounds into a guaranteed valid RAGConfig."""
    data = dict(raw)
    bm25 = round(max(0.0, min(1.0, float(data.get("bm25_weight", 0.5)))), 2)
    vec = round(1.0 - bm25, 2)
    recall_k = max(5, min(30, int(data.get("recall_top_k", 10))))
    rerank_k = max(1, min(10, min(recall_k, int(data.get("rerank_top_k", 3)))))
    threshold = round(max(0.0, min(1.0, float(data.get("rerank_threshold", 0.4)))), 2)
    max_ctx = max(500, min(4000, int(data.get("max_context_tokens", 1400))))
    profile = data.get("index_profile", "chunk_1024")
    if profile not in ("chunk_512", "chunk_1024"):
        profile = "chunk_1024"
    fusion_strategy = data.get("fusion_strategy", "weighted")
    if fusion_strategy not in ("weighted", "rrf"):
        fusion_strategy = "weighted"
    rrf_k = max(10, min(200, int(data.get("rrf_k", 60))))
    return RAGConfig(
        index_profile=profile,
        fusion_strategy=fusion_strategy,
        rrf_k=rrf_k,
        bm25_weight=bm25,
        vector_weight=vec,
        recall_top_k=recall_k,
        rerank_top_k=rerank_k,
        rerank_threshold=threshold,
        enable_query_rewrite=bool(data.get("enable_query_rewrite", False)),
        max_context_tokens=max_ctx,
    )


def arbitrate_proposals(
    round_num: int,
    current_best: RAGConfig,
    baseline_metrics: EvalMetrics,
    retrieval_proposal: SpecialistProposal | None,
    grounding_proposal: SpecialistProposal | None,
    tested_fingerprints: set[str],
    thresholds: GuardrailThresholds = GuardrailThresholds(),
    max_candidates: int = 3,
    clients: ModelClients | None = None,
    *,
    baseline_config: RAGConfig | None = None,
    round_summaries: list[dict[str, Any]] | None = None,
    tested_configs: list[dict[str, Any]] | None = None,
) -> ArbitrationResult:
    """Fuse specialist proposals, resolve conflicts, and emit 2~3 unique Pareto configs."""
    base_dict = current_best.normalized_dict()
    r_changes = (
        dict(retrieval_proposal.proposed_changes)
        if retrieval_proposal and not retrieval_proposal.skipped
        else {}
    )
    g_changes = (
        dict(grounding_proposal.proposed_changes)
        if grounding_proposal and not grounding_proposal.skipped
        else {}
    )

    # Naive merged proposal before budget arbitration
    naive_merged = dict(base_dict)
    naive_merged.update(r_changes)
    naive_merged.update(g_changes)
    if "bm25_weight" in naive_merged:
        naive_merged["vector_weight"] = round(1.0 - float(naive_merged["bm25_weight"]), 2)

    conflicts: list[ConflictResolution] = []

    # Check 1: Cross-parameter bound conflict (rerank_top_k vs recall_top_k)
    if int(naive_merged["rerank_top_k"]) > int(naive_merged["recall_top_k"]):
        naive_merged["rerank_top_k"] = int(naive_merged["recall_top_k"])
        conflicts.append(
            ConflictResolution(
                conflict_type="PARAMETER_BOUND_CONFLICT",
                description="Proposed rerank_top_k exceeded recall_top_k.",
                involved_specialists=["retrieval_specialist", "grounding_specialist"],
                resolution_strategy="Clamp rerank_top_k <= recall_top_k.",
                compromise_params={"rerank_top_k": naive_merged["rerank_top_k"]},
            )
        )

    naive_cfg = _sanitize_config_dict(naive_merged)
    ref_cfg = baseline_config or current_best
    latency_budget = baseline_metrics.p95_latency_ms * thresholds.max_latency_ratio
    token_budget = baseline_metrics.avg_total_tokens * thresholds.max_tokens_ratio

    projected_latency = _estimate_latency_ms(
        naive_cfg,
        reference_cfg=ref_cfg,
        reference_metrics=baseline_metrics,
    )
    projected_tokens = _estimate_tokens(
        naive_cfg,
        reference_cfg=ref_cfg,
        reference_metrics=baseline_metrics,
    )

    balanced_dict = naive_cfg.normalized_dict()

    # Check 2: Latency budget conflict (e.g., query_rewrite + high recall_top_k + chunk_1024)
    if baseline_metrics.p95_latency_ms > 0 and projected_latency > latency_budget * 0.95:
        compromise: dict[str, Any] = {}
        if balanced_dict["enable_query_rewrite"]:
            balanced_dict["enable_query_rewrite"] = False
            compromise["enable_query_rewrite"] = False
        if int(balanced_dict["recall_top_k"]) > 10:
            balanced_dict["recall_top_k"] = 10
            compromise["recall_top_k"] = 10
        conflicts.append(
            ConflictResolution(
                conflict_type="LATENCY_BUDGET_CONFLICT",
                description=(
                    f"Merged proposal projected P95 latency ({projected_latency:.1f}ms) risks "
                    f"breaching {thresholds.max_latency_ratio:.1f}x baseline guardrail "
                    f"({latency_budget:.1f}ms)."
                ),
                involved_specialists=["retrieval_specialist", "grounding_specialist"],
                resolution_strategy=(
                    "Disable enable_query_rewrite and cap recall_top_k=10 in the Balanced Pareto "
                    "candidate while splitting a separate Recall-Focused candidate."
                ),
                compromise_params=compromise,
            )
        )

    # Check 3: Token budget conflict (e.g., chunk_1024 + wide context + large rerank_top_k)
    if baseline_metrics.avg_total_tokens > 0 and projected_tokens > token_budget * 0.95:
        compromise_tok: dict[str, Any] = {}
        if int(balanced_dict["rerank_top_k"]) > 3:
            balanced_dict["rerank_top_k"] = 3
            compromise_tok["rerank_top_k"] = 3
        if int(balanced_dict["max_context_tokens"]) > 1500:
            balanced_dict["max_context_tokens"] = 1500
            compromise_tok["max_context_tokens"] = 1500
        conflicts.append(
            ConflictResolution(
                conflict_type="TOKEN_BUDGET_CONFLICT",
                description=(
                    f"Merged proposal projected tokens ({projected_tokens:.0f}) risks exceeding "
                    f"{thresholds.max_tokens_ratio:.1f}x baseline guardrail ({token_budget:.0f})."
                ),
                involved_specialists=["retrieval_specialist", "grounding_specialist"],
                resolution_strategy=(
                    "Cap rerank_top_k<=3 and max_context_tokens<=1500 to keep token growth safe."
                ),
                compromise_params=compromise_tok,
            )
        )

    # Construct Pareto frontier candidates (aim for 3 distinct, non-historical configs)
    balanced_cfg = _sanitize_config_dict(balanced_dict)

    precision_dict = balanced_cfg.normalized_dict()
    precision_dict["rerank_threshold"] = round(
        min(0.46, max(0.38, float(precision_dict["rerank_threshold"]) + 0.03)), 2
    )
    precision_dict["rerank_top_k"] = max(2, min(3, int(precision_dict["rerank_top_k"])))
    precision_dict["bm25_weight"] = round(
        min(0.60, max(0.50, float(precision_dict["bm25_weight"]))), 2
    )
    precision_dict["vector_weight"] = round(1.0 - float(precision_dict["bm25_weight"]), 2)
    precision_cfg = _sanitize_config_dict(precision_dict)

    recall_dict = balanced_cfg.normalized_dict()
    recall_dict["index_profile"] = "chunk_1024"
    recall_dict["bm25_weight"] = round(
        min(0.70, max(0.55, float(recall_dict["bm25_weight"]) + 0.08)), 2
    )
    recall_dict["vector_weight"] = round(1.0 - float(recall_dict["bm25_weight"]), 2)
    recall_dict["recall_top_k"] = min(14, max(10, int(recall_dict["recall_top_k"]) + 2))
    recall_dict["rerank_threshold"] = round(
        max(0.35, float(recall_dict["rerank_threshold"]) - 0.03), 2
    )
    recall_cfg = _sanitize_config_dict(recall_dict)

    # Round-aware exploration fallbacks to guarantee fresh deduplicated candidates in rounds 2 & 3
    rrf_probe_k = 60 if balanced_cfg.fusion_strategy != "rrf" else (
        40 if balanced_cfg.rrf_k != 40 else 80
    )
    rrf_probe_cfg = _sanitize_config_dict(
        {
            **balanced_cfg.normalized_dict(),
            "fusion_strategy": "rrf",
            "rrf_k": rrf_probe_k,
        }
    )

    exploration_pool: list[tuple[str, str, RAGConfig, str]] = [
        (
            f"R{round_num}-A: Balanced Pareto",
            "balanced_pareto",
            balanced_cfg,
            "Applies both specialists' core fixes while respecting latency and token guardrails.",
        ),
        (
            f"R{round_num}-B: High-Precision Grounding",
            "precision_grounding",
            precision_cfg,
            "Tighter rerank cutoff and compact context to maximize faithfulness and abstention.",
        ),
        (
            f"R{round_num}-C: High-Recall Hybrid",
            "high_recall_hybrid",
            recall_cfg,
            "Higher BM25 weight and chunk_1024 recall depth to capture rare codes and long SOPs.",
        ),
        (
            f"R{round_num}-D: RRF Rank-Fusion Probe",
            "rrf_hybrid_fusion",
            rrf_probe_cfg,
            "Uses Reciprocal Rank Fusion (RRF) for scale-invariant BM25 and vector rank blending.",
        ),
        (
            f"R{round_num}-E: Lean Low-Latency",
            "lean_latency",
            _sanitize_config_dict(
                {
                    **balanced_cfg.normalized_dict(),
                    "recall_top_k": 8,
                    "rerank_top_k": 2,
                    "rerank_threshold": round(min(0.45, balanced_cfg.rerank_threshold + 0.02), 2),
                    "enable_query_rewrite": False,
                    "max_context_tokens": 1200,
                }
            ),
            "Minimizes P95 latency and token footprint while keeping strict rerank filtering.",
        ),
        (
            f"R{round_num}-F: Rewrite-Assisted Recall",
            "rewrite_assisted",
            _sanitize_config_dict(
                {
                    **balanced_cfg.normalized_dict(),
                    "recall_top_k": 8,
                    "rerank_top_k": 3,
                    "enable_query_rewrite": True,
                    "rerank_threshold": 0.40,
                }
            ),
            "Tests query rewrite with tighter recall_top_k to contain latency overhead.",
        ),
        (
            f"R{round_num}-G: Fine-Threshold Sweep",
            "threshold_sweep",
            _sanitize_config_dict(
                {
                    **balanced_cfg.normalized_dict(),
                    "bm25_weight": 0.45,
                    "vector_weight": 0.55,
                    "recall_top_k": 11,
                    "rerank_top_k": 3,
                    "rerank_threshold": 0.39,
                    "max_context_tokens": 1600,
                }
            ),
            "Explores balanced BM25/vector fusion with moderate threshold and wider context.",
        ),
    ]

    selected: list[CandidatePlan] = []
    seen_now: set[str] = set(tested_fingerprints)
    deduplicated_count = 0
    reasoning_mode: Literal["deterministic_mock", "llm", "llm_fallback"] = "deterministic_mock"

    # Real LLM arbitration mode when MOCK_MODE=false (strictly sanitized and deduplicated!)
    if clients is not None and not clients.mock_mode:
        sys_prompt = (
            "You are the Budget Arbitrator in a multi-agent RAG auto-tuner. "
            "Combine retrieval_proposal and grounding_proposal while respecting hard latency "
            f"({thresholds.max_latency_ratio}x baseline) and token "
            f"({thresholds.max_tokens_ratio}x baseline) guardrails. "
            "Inspect round_summaries and tested_configs carefully so you NEVER repeat previously "
            "tested configurations or regress against prior metrics/failure breakdowns. "
            "Return strictly JSON with keys: conflicts (list of {conflict_type, description, "
            "resolution_strategy, compromise_params}) and candidates (list of 2-3 objects with "
            "{label, strategy, expected_tradeoff, config}). Every config must have valid "
            "RAGConfig fields: fusion_strategy ('weighted'|'rrf'), rrf_k (10..200), "
            "bm25_weight + vector_weight = 1.0, rerank_top_k <= recall_top_k."
        )
        user_payload = {
            "round_num": round_num,
            "current_best": base_dict,
            "baseline_guardrails": {
                "baseline_p95_latency_ms": round(baseline_metrics.p95_latency_ms, 2),
                "p95_latency_limit_ms": round(latency_budget, 2),
                "projected_merged_latency_ms": round(projected_latency, 2),
                "baseline_avg_tokens": round(baseline_metrics.avg_total_tokens, 1),
                "avg_tokens_limit": round(token_budget, 1),
                "projected_merged_tokens": round(projected_tokens, 1),
            },
            "retrieval_proposal": r_changes,
            "grounding_proposal": g_changes,
            "round_summaries": list(round_summaries or [])[-6:],
            "tested_configs": list(tested_configs or [])[-12:],
        }
        try:
            llm_out = clients.structured_chat(
                sys_prompt,
                json.dumps(user_payload, ensure_ascii=False),
            )
            llm_cands = llm_out.get("candidates")
            added_from_llm = 0
            if isinstance(llm_cands, list):
                for idx, item in enumerate(llm_cands):
                    if not isinstance(item, dict) or not isinstance(item.get("config"), dict):
                        continue
                    merged_cfg = {**base_dict, **item["config"]}
                    cfg = _sanitize_config_dict(merged_cfg)
                    fp = cfg.fingerprint()
                    if fp in seen_now:
                        deduplicated_count += 1
                        continue
                    seen_now.add(fp)
                    selected.append(
                        CandidatePlan(
                            label=str(item.get("label") or f"R{round_num}-LLM-{idx + 1}"),
                            strategy=str(item.get("strategy") or "llm_pareto"),
                            config=cfg,
                            expected_tradeoff=str(
                                item.get("expected_tradeoff") or "LLM-synthesized Pareto candidate."
                            ),
                        )
                    )
                    added_from_llm += 1
                    if len(selected) >= max_candidates:
                        break
            llm_conflicts = llm_out.get("conflicts")
            if isinstance(llm_conflicts, list):
                existing_types = {c.conflict_type for c in conflicts}
                for item in llm_conflicts:
                    if not isinstance(item, dict):
                        continue
                    ctype = str(item.get("conflict_type") or "LLM_TRADEOFF")
                    if ctype in existing_types:
                        continue
                    conflicts.append(
                        ConflictResolution(
                            conflict_type=ctype,
                            description=str(item.get("description") or ""),
                            involved_specialists=["retrieval_specialist", "grounding_specialist"],
                            resolution_strategy=str(item.get("resolution_strategy") or ""),
                            compromise_params=(
                                dict(item.get("compromise_params"))
                                if isinstance(item.get("compromise_params"), dict)
                                else {}
                            ),
                        )
                    )
            reasoning_mode = "llm" if added_from_llm > 0 else "llm_fallback"
        except Exception:
            reasoning_mode = "llm_fallback"

    # Fill remaining slots from deterministic Pareto frontier (guarantees 2-3 unique candidates)
    for label, strategy, cfg, tradeoff in exploration_pool:
        if len(selected) >= max_candidates:
            break
        fp = cfg.fingerprint()
        if fp in seen_now:
            deduplicated_count += 1
            continue
        seen_now.add(fp)
        selected.append(
            CandidatePlan(
                label=label,
                strategy=strategy,
                config=cfg,
                expected_tradeoff=tradeoff,
            )
        )

    summary = (
        f"Round {round_num} arbitration ({reasoning_mode}) synthesized {len(selected)} unique "
        f"Pareto candidates (resolved {len(conflicts)} conflict(s), "
        f"filtered {deduplicated_count} duplicate(s))."
    )
    return ArbitrationResult(
        round_num=round_num,
        reasoning_mode=reasoning_mode,
        conflicts=conflicts,
        candidates=selected,
        deduplicated_count=deduplicated_count,
        summary=summary,
    )
