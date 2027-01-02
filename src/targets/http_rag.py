"""Generic HTTP RAG target adapter enabling any external RAG API to plug into AutoTuner."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.api.security import sign_webhook_payload, validate_target_url
from src.evaluator.judge import FaithfulnessJudge

if TYPE_CHECKING:
    from src.evaluator.holdout_generator import CorpusDocument
from src.rag_engine.clients import (
    ModelClients,
    estimate_tokens,
    get_model_clients,
    is_abstention_response,
)
from src.rag_engine.usage import record_usage
from src.targets.base import (
    ExternalEvalMetrics,
    ExternalQuerySample,
    ExternalQueryTrace,
    ExternalSearchConfig,
    ExternalTargetAdapter,
    TargetApplyResult,
    TargetHealth,
    TargetLiveQueryResult,
    TargetProfile,
    TargetQueryHit,
    compute_external_ndcg_at_k,
    load_flexible_dataset,
    split_stratified_dev_holdout,
)
from src.targets.param_space import ParamSpace
from src.targets.sqlite_hybrid import (
    aggregate_external_traces,
    classify_external_failure,
    judge_external_traces,
)


class _RetryableHttpStatusError(RuntimeError):
    """Internal wrapper to retry transient 429/5xx HTTP responses via tenacity."""

    def __init__(self, response: httpx.Response) -> None:
        super().__init__(f"Retryable HTTP status {response.status_code}")
        self.response = response


def _is_retryable_http_exception(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            _RetryableHttpStatusError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            httpx.TransportError,
        ),
    )


class HttpRagTarget(ExternalTargetAdapter):
    """Connects any third-party HTTP RAG service via standard query_url and optional apply_url."""

    def __init__(
        self,
        profile: TargetProfile,
        http_client: httpx.Client | None = None,
        clients: ModelClients | None = None,
    ) -> None:
        super().__init__(profile)
        s = profile.settings
        self.query_url = validate_target_url(str(s["query_url"])).rstrip("/")
        self.apply_url = (
            validate_target_url(str(s["apply_url"])).rstrip("/") if s.get("apply_url") else None
        )
        self.health_url = (
            validate_target_url(str(s["health_url"])).rstrip("/") if s.get("health_url") else None
        )
        self.schema_url = (
            validate_target_url(str(s["schema_url"])).rstrip("/") if s.get("schema_url") else None
        )
        self.corpus_url = (
            validate_target_url(str(s["corpus_url"])).rstrip("/") if s.get("corpus_url") else None
        )
        self._inline_param_space: ParamSpace | None = (
            ParamSpace.model_validate(s["param_space"])
            if s.get("param_space") is not None
            else None
        )
        self._cached_param_space: ParamSpace | None = None
        secret_env = str(s.get("webhook_secret_env", "")).strip()
        resolved_webhook_secret = (
            str(s.get("webhook_secret") or "").strip()
            or (os.getenv(secret_env, "").strip() if secret_env else "")
            or os.getenv("WEBHOOK_SIGNING_SECRET", "").strip()
        )
        self.webhook_secret = resolved_webhook_secret or None
        self.dataset_path = Path(str(s["dataset_path"]))
        self.publish_config_path = Path(
            str(s.get("publish_config_path", f"configs/targets/{profile.target_id}.tuned.json"))
        )
        self.timeout_sec = float(s.get("timeout_sec", 30.0))
        self.max_retries = max(
            1,
            int(s.get("max_retries", os.getenv("HTTP_RAG_MAX_RETRIES", "3"))),
        )
        self.retry_min_wait = float(
            s.get("retry_min_wait", os.getenv("HTTP_RAG_RETRY_MIN_WAIT_SEC", "0.1"))
        )
        self.retry_max_wait = float(
            s.get("retry_max_wait", os.getenv("HTTP_RAG_RETRY_MAX_WAIT_SEC", "2.0"))
        )
        self.headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key_env = str(s.get("api_key_env", "")).strip()
        resolved_api_key = (
            str(s.get("api_key") or "").strip()
            or (os.getenv(api_key_env, "").strip() if api_key_env else "")
        )
        if resolved_api_key:
            header_name = str(s.get("api_key_header", "Authorization"))
            val = resolved_api_key
            if header_name.lower() == "authorization" and not val.lower().startswith("bearer "):
                val = f"Bearer {val}"
            self.headers[header_name] = val
        self._client_lock = threading.Lock()
        self._owns_client = http_client is None
        self._client: httpx.Client | None = http_client
        self._closed = False
        if self._owns_client:
            atexit.register(self.close)
        self.clients = clients or get_model_clients()
        self.judge = FaithfulnessJudge(clients=self.clients)

    def _get_http_client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(
                    timeout=self.timeout_sec,
                    follow_redirects=False,
                    limits=httpx.Limits(
                        max_connections=20,
                        max_keepalive_connections=10,
                    ),
                )
                self._owns_client = True
                self._closed = False
            return self._client

    def close(self) -> None:
        """Close owned persistent httpx.Client connection pool cleanly."""
        with self._client_lock:
            if self._owns_client and self._client is not None and not self._closed:
                self._closed = True
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    def __enter__(self) -> HttpRagTarget:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def param_space(self) -> ParamSpace | None:
        if self._inline_param_space is not None:
            return self._inline_param_space
        if self._cached_param_space is not None:
            return self._cached_param_space
        if self.schema_url:
            try:
                resp = self._request("GET", self.schema_url)
                if resp.status_code < 400:
                    data = resp.json()
                    raw_ps = (
                        data["param_space"]
                        if isinstance(data, dict) and isinstance(data.get("param_space"), dict)
                        else data
                    )
                    if isinstance(raw_ps, dict) and "params" in raw_ps:
                        self._cached_param_space = ParamSpace.model_validate(raw_ps)
                        return self._cached_param_space
            except Exception:
                return None
        return None

    def _normalize_config_dict(
        self, config: ExternalSearchConfig | dict[str, Any]
    ) -> dict[str, Any]:
        if isinstance(config, ExternalSearchConfig):
            return config.normalized_dict()
        ps = self.param_space()
        if ps is not None:
            return ps.sanitize_config(config, hot_only=True)
        return ExternalSearchConfig.model_validate(config).normalized_dict()

    def _safe_failure_config(
        self, config: ExternalSearchConfig | dict[str, Any]
    ) -> ExternalSearchConfig:
        if isinstance(config, ExternalSearchConfig):
            return config
        kwargs: dict[str, Any] = {}
        raw_top_k = config.get("top_k")
        if isinstance(raw_top_k, int) and not isinstance(raw_top_k, bool):
            kwargs["top_k"] = max(1, min(10, raw_top_k))
        raw_min_score = config.get("min_score")
        if isinstance(raw_min_score, (int, float)) and not isinstance(raw_min_score, bool):
            kwargs["min_score"] = max(0.0, min(0.95, float(raw_min_score)))
        raw_min_vec = config.get("min_vector_score")
        if isinstance(raw_min_vec, (int, float)) and not isinstance(raw_min_vec, bool):
            kwargs["min_vector_score"] = max(0.0, min(0.95, float(raw_min_vec)))
        return ExternalSearchConfig(**kwargs)

    def baseline_config(self) -> ExternalSearchConfig | dict[str, Any]:
        raw = self.profile.settings.get("baseline_config")
        ps = self.param_space()
        if ps is not None:
            return ps.sanitize_config(raw if isinstance(raw, dict) else {}, hot_only=True)
        if isinstance(raw, dict):
            return ExternalSearchConfig.model_validate(raw)
        return ExternalSearchConfig()

    def _request(
        self,
        method: str,
        url: str,
        json_body: dict[str, Any] | None = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        validated_url = validate_target_url(url)
        req_headers = headers if headers is not None else self.headers
        kwargs: dict[str, Any] = {"headers": req_headers}
        if content is not None:
            kwargs["content"] = content
        elif json_body is not None:
            kwargs["json"] = json_body

        client = self._get_http_client()
        retrying = Retrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(
                multiplier=self.retry_min_wait,
                min=self.retry_min_wait,
                max=self.retry_max_wait,
            ),
            retry=retry_if_exception(_is_retryable_http_exception),
            reraise=True,
        )

        def _send_once() -> httpx.Response:
            # Re-validate target URL before every attempt to defend against DNS rebinding
            safe_url = validate_target_url(validated_url)
            resp = client.request(method, safe_url, follow_redirects=False, **kwargs)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise _RetryableHttpStatusError(resp)
            return resp

        try:
            return retrying(_send_once)
        except _RetryableHttpStatusError as exc:
            return exc.response

    def inspect(self) -> TargetHealth:
        ds_exists = self.dataset_path.exists()
        dev_n = 0
        hold_n = 0
        presets: list[dict[str, str]] = []
        if ds_exists:
            samples = load_flexible_dataset(self.dataset_path)
            dev, holdout = split_stratified_dev_holdout(samples)
            dev_n = len(dev)
            hold_n = len(holdout)
            for s in samples[:4]:
                presets.append({"label": f"{s.id}: {s.query[:22]}", "query": s.query})

        reachable = True
        err: str | None = None
        if self.health_url:
            try:
                resp = self._request("GET", self.health_url)
                reachable = resp.status_code < 400
                if not reachable:
                    err = f"Health endpoint returned HTTP {resp.status_code}"
            except Exception as exc:
                reachable = False
                err = f"Health check failed: {exc}"

        ps = self.param_space()

        return TargetHealth(
            target_id=self.profile.target_id,
            name=self.profile.name,
            kind=self.profile.kind,
            available=ds_exists and reachable,
            dev_count=dev_n,
            holdout_count=hold_n,
            publish_destination=self.apply_url or str(self.publish_config_path),
            supports_source_patch=self.apply_url is not None,
            preset_queries=presets,
            details={
                "query_url": self.query_url,
                "apply_url": self.apply_url,
                "health_url": self.health_url,
                "schema_url": self.schema_url,
                "corpus_url": self.corpus_url,
                "has_custom_param_space": ps is not None,
                "hot_param_names": sorted(ps.hot_param_names()) if ps is not None else [],
                "dataset_path": str(self.dataset_path),
            },
            error=err,
        )

    def load_dev_samples(self) -> list[ExternalQuerySample]:
        dev, _ = split_stratified_dev_holdout(load_flexible_dataset(self.dataset_path))
        return dev

    def load_holdout_samples(self) -> list[ExternalQuerySample]:
        _, holdout = split_stratified_dev_holdout(load_flexible_dataset(self.dataset_path))
        return holdout

    def sample_corpus_docs(self, limit: int = 24) -> list[CorpusDocument]:
        """Optionally fetch corpus documents from GET corpus_url for Blind Examiner Holdout."""
        if not self.corpus_url:
            return []
        from src.evaluator.holdout_generator import CorpusDocument
        try:
            resp = self._request("GET", self.corpus_url)
            if resp.status_code >= 400:
                return []
            data = resp.json()
            if isinstance(data, dict):
                raw_docs = data.get("documents", data.get("docs", []))
            elif isinstance(data, list):
                raw_docs = data
            else:
                return []
            if not isinstance(raw_docs, list):
                return []
            docs: list[CorpusDocument] = []
            max_items = max(1, int(limit))
            for idx, item in enumerate(raw_docs):
                if len(docs) >= max_items:
                    break
                if not isinstance(item, dict):
                    continue
                content = str(item.get("content", item.get("text", ""))).strip()
                if not content:
                    continue
                doc_id = str(item.get("doc_id") or item.get("id") or f"doc-{idx + 1}").strip()
                docs.append(
                    CorpusDocument(
                        doc_id=doc_id,
                        title=str(item.get("title", "")).strip() or doc_id,
                        content=content,
                        doc_type=str(item.get("doc_type", "doc")).strip() or "doc",
                    )
                )
            return docs
        except Exception:
            return []

    def _call_query(
        self,
        query: str,
        config: ExternalSearchConfig | dict[str, Any],
    ) -> tuple[list[TargetQueryHit], list[TargetQueryHit], float, float, str, bool]:
        t0 = time.perf_counter()
        resp = self._request(
            "POST",
            self.query_url,
            json_body={"query": query, "config": self._normalize_config_dict(config)},
        )
        resp.raise_for_status()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        data = resp.json()
        is_local = (
            "127.0.0.1" in self.query_url.lower()
            or "localhost" in self.query_url.lower()
            or ".local" in self.query_url.lower()
        )
        record_usage(
            "external_http_query",
            calls=1,
            prompt_tokens=estimate_tokens(query),
            is_local=is_local,
        )

        def _parse_hits(raw_list: list[dict[str, Any]]) -> list[TargetQueryHit]:
            out: list[TargetQueryHit] = []
            for item in raw_list:
                content = str(item.get("content", item.get("text", "")))
                doc_id = str(item.get("doc_id", item.get("id", "unknown")))
                out.append(
                    TargetQueryHit(
                        doc_id=doc_id,
                        doc_type=str(item.get("doc_type", "chunk")),
                        title=str(item.get("title", "")),
                        content=content,
                        content_preview=content[:240].replace("\n", " "),
                        score=round(float(item.get("score", 0.0)), 4),
                        vector_score=round(
                            float(item.get("vector_score", item.get("score", 0.0))), 4
                        ),
                        text_score=round(float(item.get("text_score", 0.0)), 4),
                        entity_key=str(item.get("entity_key", doc_id)),
                        rescued_by_fts=bool(item.get("rescued_by_fts", False)),
                    )
                )
            return out

        hits = _parse_hits(data.get("hits", data.get("chunks", [])))
        raw_top5 = _parse_hits(data.get("raw_top5", [])) or hits[:5]
        embed_ms = float(data.get("embed_ms", 0.0))
        search_ms = float(data.get("search_ms", data.get("latency_ms", elapsed_ms)))
        answer = str(data.get("answer", "") or "")
        raw_abstained = data.get("abstained")
        if raw_abstained is not None:
            abstained = bool(raw_abstained)
        else:
            abstained = len(hits) == 0 or is_abstention_response(answer)
        return hits, raw_top5, embed_ms, search_ms, answer, abstained

    def evaluate_samples(
        self,
        samples: list[ExternalQuerySample],
        config: ExternalSearchConfig | dict[str, Any],
        baseline_chars: float | None = None,
    ) -> tuple[ExternalEvalMetrics, list[ExternalQueryTrace]]:
        traces: list[ExternalQueryTrace] = []
        embed_times: list[float] = []
        search_times: list[float] = []
        failure_cfg = self._safe_failure_config(config)

        for sample in samples:
            hits, raw_top5, emb_ms, s_ms, answer, abstained = self._call_query(sample.query, config)
            embed_times.append(emb_ms)
            search_times.append(s_ms)
            top_raw = raw_top5[0] if raw_top5 else None
            returned_chars = sum(len(h.title) + len(h.content) for h in hits)
            ndcg_val = compute_external_ndcg_at_k(sample, hits)

            if sample.category == "positive":
                blob = " ".join(f"{h.title} {h.content}".lower() for h in hits)
                if sample.expected_terms:
                    matched = [t for t in sample.expected_terms if t.lower() in blob]
                    missed = [t for t in sample.expected_terms if t.lower() not in blob]
                    cov = len(matched) / len(sample.expected_terms)
                    hit_ok = len(matched) > 0
                    mrr = 0.0
                    for rank, h in enumerate(hits, start=1):
                        hb = f"{h.title} {h.content}".lower()
                        if any(t.lower() in hb for t in sample.expected_terms):
                            mrr = 1.0 / rank
                            break
                else:
                    exp_set = set(sample.expected_doc_ids)
                    got_ids = [h.doc_id for h in hits]
                    matched = [d for d in sample.expected_doc_ids if d in got_ids]
                    missed = [d for d in sample.expected_doc_ids if d not in got_ids]
                    cov = len(matched) / max(1, len(exp_set))
                    hit_ok = cov > 0
                    mrr = next(
                        (1.0 / r for r, d in enumerate(got_ids, start=1) if d in exp_set),
                        0.0,
                    )
                f_cat, f_detail = classify_external_failure(
                    sample, failure_cfg, hits, raw_top5, matched, cov, abstained=abstained
                )
                traces.append(
                    ExternalQueryTrace(
                        sample_id=sample.id,
                        split=sample.split,
                        category=sample.category,
                        query=sample.query,
                        expected_terms=list(sample.expected_terms),
                        expected_doc_ids=list(sample.expected_doc_ids),
                        matched_terms=matched,
                        missed_terms=missed,
                        term_coverage=round(cov, 4),
                        hit_success=hit_ok,
                        mrr=round(mrr, 4),
                        ndcg_at_k=ndcg_val,
                        top_raw_vector_score=top_raw.vector_score if top_raw else 0.0,
                        top_raw_doc_id=top_raw.doc_id if top_raw else "",
                        top_raw_title=top_raw.title if top_raw else "",
                        returned_chars=returned_chars,
                        embed_ms=emb_ms,
                        search_ms=s_ms,
                        answer=answer,
                        abstained=abstained,
                        hits=hits,
                        failure_category=f_cat,
                        failure_detail=f_detail,
                    )
                )
            else:
                is_fp = len(hits) > 0
                f_cat, f_detail = classify_external_failure(
                    sample, failure_cfg, hits, raw_top5, [], 0.0, abstained=abstained
                )
                traces.append(
                    ExternalQueryTrace(
                        sample_id=sample.id,
                        split=sample.split,
                        category=sample.category,
                        query=sample.query,
                        term_coverage=0.0 if is_fp else 1.0,
                        hit_success=not is_fp,
                        mrr=0.0 if is_fp else 1.0,
                        ndcg_at_k=ndcg_val,
                        false_positive=is_fp,
                        top_raw_vector_score=top_raw.vector_score if top_raw else 0.0,
                        top_raw_doc_id=top_raw.doc_id if top_raw else "",
                        top_raw_title=top_raw.title if top_raw else "",
                        returned_chars=returned_chars,
                        embed_ms=emb_ms,
                        search_ms=s_ms,
                        answer=answer,
                        abstained=abstained,
                        hits=hits,
                        failure_category=f_cat,
                        failure_detail=f_detail,
                    )
                )

        traces = judge_external_traces(traces, self.judge)
        return aggregate_external_traces(traces, embed_times, search_times, baseline_chars), traces

    def run_live_query(
        self,
        query: str,
        baseline_cfg: ExternalSearchConfig | dict[str, Any] | None = None,
        tuned_cfg: ExternalSearchConfig | dict[str, Any] | None = None,
    ) -> TargetLiveQueryResult:
        b_cfg = baseline_cfg if baseline_cfg is not None else self.baseline_config()
        t_cfg = tuned_cfg if tuned_cfg is not None else b_cfg
        b_hits, b_raw, emb_ms, b_ms, b_ans, b_abs = self._call_query(query, b_cfg)
        t_hits, _, _, t_ms, t_ans, t_abs = self._call_query(query, t_cfg)
        return TargetLiveQueryResult(
            target_id=self.profile.target_id,
            query=query,
            embed_ms=emb_ms,
            baseline={
                "config": self._normalize_config_dict(b_cfg),
                "search_ms": b_ms,
                "hit_count": len(b_hits),
                "answer": b_ans,
                "abstained": b_abs,
                "hits": [h.model_dump(mode="json") for h in b_hits],
                "raw_top5": [h.model_dump(mode="json") for h in b_raw],
            },
            tuned={
                "config": self._normalize_config_dict(t_cfg),
                "search_ms": t_ms,
                "hit_count": len(t_hits),
                "answer": t_ans,
                "abstained": t_abs,
                "hits": [h.model_dump(mode="json") for h in t_hits],
            },
        )

    def apply_config(
        self,
        config: ExternalSearchConfig | dict[str, Any],
        apply_mode: str = "config_file",
        thread_id: str = "",
        reviewer: str = "",
        idempotency_key: str | None = None,
    ) -> TargetApplyResult:
        payload = {
            "target_id": self.profile.target_id,
            "thread_id": thread_id,
            "reviewer": reviewer,
            "applied_at": datetime.now(UTC).isoformat(),
            "config": self._normalize_config_dict(config),
        }
        self.publish_config_path.parent.mkdir(parents=True, exist_ok=True)
        self.publish_config_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if self.apply_url and apply_mode in {"webhook", "patch_source", "auto"}:
            raw_bytes = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
            req_headers = dict(self.headers)
            resolved_idem = (
                (idempotency_key or "").strip()
                or (f"{thread_id}:apply" if thread_id else "")
                or hashlib.sha256(raw_bytes).hexdigest()[:16]
            )
            req_headers["X-Idempotency-Key"] = resolved_idem
            if self.webhook_secret:
                req_headers.update(sign_webhook_payload(raw_bytes, self.webhook_secret))
            resp = self._request("POST", self.apply_url, content=raw_bytes, headers=req_headers)
            resp.raise_for_status()
            return TargetApplyResult(
                target_id=self.profile.target_id,
                applied=True,
                method="http_webhook",
                destination=self.apply_url,
                summary=(
                    f"Hot-applied tuned config via POST {self.apply_url} (HTTP {resp.status_code})."
                ),
            )

        return TargetApplyResult(
            target_id=self.profile.target_id,
            applied=True,
            method="json_file",
            destination=str(self.publish_config_path),
            summary=f"Saved tuned config to {self.publish_config_path}.",
        )

    def render_patch_snippet(self, config: ExternalSearchConfig | dict[str, Any]) -> str:
        return json.dumps(self._normalize_config_dict(config), indent=2, ensure_ascii=False)
