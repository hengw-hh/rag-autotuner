"""Unified OpenAI-compatible LLM, Embedding, and Rerank clients with deterministic MOCK_MODE."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import (
    AsyncRetrying,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.rag_engine.usage import (
    check_budget_before_call,
    record_judge_parse_error,
    record_usage,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

load_dotenv()

ABSTAIN_PREFIX = "Insufficient evidence in knowledge base:"
EMBEDDING_DIM = 256

_QUERY_EXPANSIONS: dict[str, str] = {
    "sop": "Standard Operating Procedure",
    "dr": "Disaster Recovery",
    "hpa": "Horizontal Pod Autoscaler",
    "vpa": "Vertical Pod Autoscaler",
    "kms": "Key Management Service",
    "cdc": "Change Data Capture",
    "mtls": "mutual TLS certificate",
    "sni": "Server Name Indication",
    "bgp": "Border Gateway Protocol Anycast",
    "oom": "Out Of Memory cgroup SIGKILL",
    "pdb": "PodDisruptionBudget",
    "rpo": "Recovery Point Objective",
    "rto": "Recovery Time Objective",
    "dlq": "dead-letter queue webhook_dlq",
    "rollback": "abort undo revert failover",
}

_STOPWORDS = {
    "the",
    "is",
    "are",
    "was",
    "were",
    "what",
    "which",
    "when",
    "where",
    "who",
    "why",
    "how",
    "does",
    "do",
    "did",
    "for",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "with",
    "from",
    "as",
    "an",
    "a",
    "be",
    "this",
    "that",
    "it",
    "its",
    "we",
    "our",
    "should",
    "can",
    "must",
    "if",
    "not",
    "no",
    "after",
    "before",
    "during",
    "about",
    "into",
    "over",
    "under",
}

_CODE_TOKEN_RE = re.compile(r"\b[A-Z]{2,}_[A-Z0-9_]+\b")
_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

_ABSTAIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"insufficient\s+evidence\s+in\s+(the\s+)?knowledge\s+base", re.IGNORECASE),
    re.compile(
        r"(cannot|can't|unable\s+to)\s+(find\s+sufficiently\s+grounded\s+evidence|"
        r"answer\s+(this|the)\s+question)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(information|evidence)\s+(is\s+)?not\s+(found|available|provided|mentioned)\s+"
        r"in\s+(the\s+)?(enterprise\s+)?(knowledge\s+base|provided\s+context|documentation)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(does|do)\s+not\s+contain\s+(enough|sufficient)\s+(information|evidence)",
        re.IGNORECASE,
    ),
    re.compile(
        r"no\s+relevant\s+(information|evidence|documentation)\s+"
        r"(was\s+)?(found|retrieved|provided|available)",
        re.IGNORECASE,
    ),
    re.compile(r"i\s+(do\s+not|don't)\s+have\s+enough\s+(information|evidence)", re.IGNORECASE),
    re.compile(
        r"(知识库中?(未找到|没有|未提及|暂无)|证据不足|无法回答|未提供相关信息|"
        r"上下文中?(未提及|没有相关)|没有足够的信息)"
    ),
)


def is_abstention_response(answer: str) -> bool:
    """Detect structured JSON or multi-form English/Chinese abstention responses."""
    text = (answer or "").strip()
    if not text:
        return False
    if text.lower().startswith(ABSTAIN_PREFIX.lower()):
        return True

    # Support structured JSON abstention payloads (e.g. {"abstained": true} / {"status": "abstain"})
    cleaned_json = text
    if cleaned_json.startswith("```"):
        lines = [ln for ln in cleaned_json.splitlines() if not ln.strip().startswith("```")]
        cleaned_json = "\n".join(lines).strip()
    if cleaned_json.startswith("{") and cleaned_json.endswith("}"):
        try:
            parsed = json.loads(cleaned_json)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            if parsed.get("abstained") is True or parsed.get("abstain") is True:
                return True
            if parsed.get("answerable") is False:
                return True
            status_val = str(parsed.get("status", "")).strip().lower()
            if status_val in {"abstain", "abstained", "insufficient_evidence", "unanswerable"}:
                return True
            inner_ans = parsed.get("answer")
            if isinstance(inner_ans, str) and inner_ans.strip():
                text = inner_ans.strip()
                if text.lower().startswith(ABSTAIN_PREFIX.lower()):
                    return True

    return any(pat.search(text) for pat in _ABSTAIN_PATTERNS)


def is_mock_mode() -> bool:
    """Return True when deterministic offline mock mode is enabled."""
    return os.getenv("MOCK_MODE", "true").strip().lower() in {"1", "true", "yes", "on"}


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator (~4 chars per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize preserving English words, technical error codes, and CJK bigrams."""
    raw_tokens = _WORD_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        clean = tok.strip(".,:;()[]{}\"'`")
        if len(clean) >= 2 and clean not in _STOPWORDS:
            tokens.append(clean)
            # Lightweight plural normalization for plain prose words (e.g. codes -> code)
            if (
                clean.isalpha()
                and len(clean) >= 5
                and clean.endswith("s")
                and not clean.endswith("ss")
            ):
                tokens.append(clean[:-1])
            # Also split hyphenated/underscored parts for partial recall, while keeping full token
            if "_" in clean or "-" in clean or "." in clean:
                for part in re.split(r"[_.\-/]+", clean):
                    if len(part) >= 2 and part not in _STOPWORDS and part != clean:
                        tokens.append(part)

    # CJK bigram tokenization so Chinese/Japanese queries and docs match cleanly in BM25
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            for idx in range(len(run) - 1):
                tokens.append(run[idx : idx + 2])
    return tokens


def _semantic_tokens(text: str) -> list[str]:
    """Semantic tokenizer for mock dense vectors: captures prose concepts + CJK bigrams."""
    raw = re.findall(r"[a-zA-Z]{3,}", text)
    out: list[str] = []
    for w in raw:
        # Real dense embeddings often under-represent rare all-caps underscore codes
        if w.isupper() and len(w) >= 3:
            continue
        lw = w.lower()
        if lw not in _STOPWORDS:
            out.append(lw)
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            out.append(run)
        else:
            for idx in range(len(run) - 1):
                out.append(run[idx : idx + 2])
    return out


def _deterministic_embed(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Produce a deterministic L2-normalized dense vector modeling coarse semantic similarity."""
    vec = [0.0] * dim
    tokens = _semantic_tokens(text)
    if not tokens:
        tokens = ["empty"]

    # Coarse semantic projection (48 shared latent dimensions + light lexical projection)
    # mirrors real bi-encoders: strong on broad topic neighborhoods, weaker on exact rare codes.
    coarse_dim = min(48, dim)
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        c_idx = int.from_bytes(digest[:2], "little") % coarse_dim
        c_sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[c_idx] += c_sign * 1.0

        if len(tok) >= 4:
            gram = tok[:4]
            gd = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
            gidx = coarse_dim + (int.from_bytes(gd[:2], "little") % max(1, dim - coarse_dim))
            gsign = 1.0 if (gd[2] & 1) == 0 else -1.0
            vec[gidx] += gsign * 0.45

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [1.0 / math.sqrt(dim)] * dim
    return [v / norm for v in vec]


def _mock_rerank_score(query: str, doc_text: str) -> float:
    """Deterministic cross-encoder simulation for exact terms, disambiguators, and completeness."""
    q_lower = query.lower()
    d_lower = doc_text.lower()

    q_codes = {c.lower() for c in _CODE_TOKEN_RE.findall(query)}
    q_tokens = set(tokenize_for_bm25(query))
    d_tokens = set(tokenize_for_bm25(doc_text))

    if not q_tokens:
        return 0.0

    # Weighted lexical coverage
    overlap = q_tokens & d_tokens
    lexical_ratio = len(overlap) / max(1, len(q_tokens))

    # Exact error code / identifier bonus or penalty
    code_bonus = 0.0
    if q_codes:
        matched_codes = sum(1 for code in q_codes if code in d_lower)
        if matched_codes == len(q_codes):
            code_bonus = 0.32
        elif matched_codes > 0:
            code_bonus = 0.12
        else:
            code_bonus = -0.18

    # Version / role disambiguator checks (handles distractor pairs cleanly)
    disambiguator_pairs = [
        ("v2", "v3"),
        ("producer", "consumer"),
        ("webhook", "settlement"),
        ("hpa", "vpa"),
        ("horizontal", "vertical"),
        ("fixed window", "token bucket"),
    ]
    disambig_adjust = 0.0
    for left, right in disambiguator_pairs:
        if left in q_lower and right not in q_lower:
            if left in d_lower and right not in d_lower:
                disambig_adjust += 0.16
            elif right in d_lower and left not in d_lower:
                disambig_adjust -= 0.22
        elif right in q_lower and left not in q_lower:
            if right in d_lower and left not in d_lower:
                disambig_adjust += 0.16
            elif left in d_lower and right not in d_lower:
                disambig_adjust -= 0.22

    # Step / rollback / table completeness check
    step_bonus = 0.0
    if "step 5" in q_lower or "rollback" in q_lower or "failback" in q_lower:
        if "step 5" in d_lower:
            step_bonus += 0.20
        else:
            step_bonus -= 0.12
    if "step 2" in q_lower:
        step_bonus += 0.16 if "step 2" in d_lower else -0.10

    # Realistic cross-encoder noise floor (~0.19) so overly low thresholds admit false positives
    raw_score = 0.19 + (0.68 * lexical_ratio) + code_bonus + disambig_adjust + step_bonus
    return round(max(0.05, min(0.99, raw_score)), 4)


def is_retryable_api_error(exc: BaseException) -> bool:
    """Return True only for transient rate-limit, timeout, connection, or 5xx API failures."""
    if isinstance(
        exc,
        (
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            InternalServerError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
        ),
    ):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


@dataclass
class CompletionOutput:
    """Normalized LLM output with token accounting."""

    text: str
    prompt_tokens: int
    completion_tokens: int


class ModelClients:
    """Single gateway for all LLM, Embedding, and Rerank calls."""

    def __init__(
        self,
        mock_mode: bool | None = None,
        *,
        timeout_sec: float | None = None,
        max_retries: int | None = None,
        retry_min_wait: float | None = None,
        retry_max_wait: float | None = None,
    ) -> None:
        self.mock_mode = is_mock_mode() if mock_mode is None else mock_mode
        self.openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        self.llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.judge_llm_model = os.getenv("JUDGE_LLM_MODEL", "").strip() or self.llm_model
        self.examiner_llm_model = os.getenv("EXAMINER_LLM_MODEL", "").strip() or self.llm_model
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.rerank_base_url = os.getenv("RERANK_BASE_URL", self.openai_base_url)
        self.rerank_api_key = os.getenv("RERANK_API_KEY", self.openai_api_key)
        self.rerank_model = os.getenv("RERANK_MODEL", "bge-reranker-v2-m3")
        self.timeout_sec = (
            float(os.getenv("OPENAI_TIMEOUT_SEC", "30.0"))
            if timeout_sec is None
            else float(timeout_sec)
        )
        self.max_retries = max(
            1,
            int(os.getenv("API_MAX_RETRIES", "3")) if max_retries is None else int(max_retries),
        )
        self.retry_min_wait = (
            float(os.getenv("API_RETRY_MIN_WAIT_SEC", "0.5"))
            if retry_min_wait is None
            else float(retry_min_wait)
        )
        self.retry_max_wait = (
            float(os.getenv("API_RETRY_MAX_WAIT_SEC", "4.0"))
            if retry_max_wait is None
            else float(retry_max_wait)
        )

        self._client_lock = threading.Lock()
        self._sync_openai: OpenAI | None = None
        self._async_openai: AsyncOpenAI | None = None
        self.judge_parse_errors: int = 0

    def _run_with_retry(self, fn: Callable[[], T]) -> T:
        retrying = Retrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(
                multiplier=self.retry_min_wait,
                min=self.retry_min_wait,
                max=self.retry_max_wait,
            ),
            retry=retry_if_exception(is_retryable_api_error),
            reraise=True,
        )
        return retrying(fn)

    async def _arun_with_retry(self, coro_factory: Callable[[], Awaitable[T]]) -> T:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(
                multiplier=self.retry_min_wait,
                min=self.retry_min_wait,
                max=self.retry_max_wait,
            ),
            retry=retry_if_exception(is_retryable_api_error),
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                return await coro_factory()
        raise RuntimeError("Unreachable retry loop exit")

    def _get_sync_openai(self) -> OpenAI:
        with self._client_lock:
            if self._sync_openai is None:
                self._sync_openai = OpenAI(
                    api_key=self.openai_api_key or "missing-key",
                    base_url=self.openai_base_url,
                    timeout=self.timeout_sec,
                    max_retries=0,
                )
            return self._sync_openai

    def _get_async_openai(self) -> AsyncOpenAI:
        with self._client_lock:
            if self._async_openai is None:
                self._async_openai = AsyncOpenAI(
                    api_key=self.openai_api_key or "missing-key",
                    base_url=self.openai_base_url,
                    timeout=self.timeout_sec,
                    max_retries=0,
                )
            return self._async_openai

    def _is_local_url(self, url: str) -> bool:
        low = url.lower()
        return "127.0.0.1" in low or "localhost" in low

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into float vectors."""
        if not texts:
            return []
        est_tokens = sum(estimate_tokens(t) for t in texts)
        check_budget_before_call("embedding", estimated_prompt_tokens=est_tokens)
        if self.mock_mode:
            record_usage("embedding", calls=1, prompt_tokens=est_tokens, is_local=True)
            return [_deterministic_embed(t) for t in texts]

        client = self._get_sync_openai()
        response = self._run_with_retry(
            lambda: client.embeddings.create(model=self.embedding_model, input=texts)
        )
        usage = getattr(response, "usage", None)
        used_tokens = int(getattr(usage, "prompt_tokens", 0) or est_tokens)
        record_usage(
            "embedding",
            calls=1,
            prompt_tokens=used_tokens,
            is_local=self._is_local_url(self.openai_base_url),
        )
        return [item.embedding for item in response.data]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([query])[0]

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """Score each candidate document in [0.0, 1.0] for relevance to query."""
        if not documents:
            return []
        est_tokens = estimate_tokens(query) + sum(estimate_tokens(d) for d in documents)
        check_budget_before_call("rerank", estimated_prompt_tokens=est_tokens)
        if self.mock_mode:
            record_usage("rerank", calls=1, prompt_tokens=est_tokens, is_local=True)
            return [_mock_rerank_score(query, doc) for doc in documents]

        url = f"{self.rerank_base_url.rstrip('/')}/rerank"
        headers = {
            "Authorization": f"Bearer {self.rerank_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.rerank_model,
            "query": query,
            "documents": documents,
        }
        def _post_rerank() -> dict[str, Any]:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json()

        data = self._run_with_retry(_post_rerank)
        record_usage(
            "rerank",
            calls=1,
            prompt_tokens=est_tokens,
            is_local=self._is_local_url(self.rerank_base_url),
        )
        scores = [0.0] * len(documents)
        for item in data.get("results", []):
            idx = int(item["index"])
            if 0 <= idx < len(scores):
                scores[idx] = float(item.get("relevance_score", item.get("score", 0.0)))
        return scores

    def rewrite_query(self, query: str) -> CompletionOutput:
        """Rewrite/expand a user query to improve technical terminology recall."""
        est_prompt = estimate_tokens(query) + 38
        check_budget_before_call(
            "query_rewrite",
            estimated_prompt_tokens=est_prompt,
            estimated_completion_tokens=estimate_tokens(query),
        )
        if self.mock_mode:
            additions: list[str] = []
            lower_q = query.lower()
            for abbr, expanded in _QUERY_EXPANSIONS.items():
                has_abbr = re.search(rf"\b{re.escape(abbr)}\b", lower_q)
                if has_abbr and expanded.lower() not in lower_q:
                    additions.append(expanded)
            rewritten = query if not additions else f"{query} ({'; '.join(additions)})"
            prompt_tokens = estimate_tokens(query) + 38
            completion_tokens = estimate_tokens(rewritten)
            record_usage(
                "query_rewrite",
                calls=1,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                is_local=True,
            )
            return CompletionOutput(
                text=rewritten,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        client = self._get_sync_openai()
        system_prompt = (
            "Rewrite the enterprise technical query to preserve exact error codes and expand "
            "abbreviations for hybrid BM25 + vector search. Return only the rewritten query."
        )
        resp = self._run_with_retry(
            lambda: client.chat.completions.create(
                model=self.llm_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
            )
        )
        content = (resp.choices[0].message.content or query).strip()
        usage = resp.usage
        p_tok = usage.prompt_tokens if usage else estimate_tokens(query)
        c_tok = usage.completion_tokens if usage else estimate_tokens(content)
        record_usage(
            "query_rewrite",
            calls=1,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            is_local=self._is_local_url(self.openai_base_url),
        )
        return CompletionOutput(
            text=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )

    def generate_answer(
        self,
        query: str,
        context_blocks: list[str],
        *,
        max_tokens: int | None = None,
    ) -> CompletionOutput:
        """Generate a grounded answer strictly from retrieved context blocks."""
        resolved_max_tokens = (
            max(64, int(os.getenv("LLM_MAX_TOKENS", "512")))
            if max_tokens is None
            else max(1, int(max_tokens))
        )
        joined_context = "\n\n---\n\n".join(context_blocks)
        est_prompt = 90 + estimate_tokens(query) + estimate_tokens(joined_context)
        check_budget_before_call(
            "rag_generation",
            estimated_prompt_tokens=est_prompt,
            estimated_completion_tokens=min(resolved_max_tokens, 128),
        )
        if self.mock_mode:
            answer = self._mock_grounded_answer(query, context_blocks)
            max_chars = resolved_max_tokens * 4
            if len(answer) > max_chars:
                answer = answer[:max_chars].rstrip()
            prompt_tokens = est_prompt
            completion_tokens = estimate_tokens(answer)
            record_usage(
                "rag_generation",
                calls=1,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                is_local=True,
            )
            return CompletionOutput(
                text=answer,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        client = self._get_sync_openai()
        system_prompt = (
            "You are an enterprise SRE documentation assistant. Answer strictly using the provided "
            "context. If the context does not contain enough evidence, reply starting with "
            f"'{ABSTAIN_PREFIX}'."
        )
        user_prompt = f"Context:\n{joined_context}\n\nQuestion:\n{query}"
        resp = self._run_with_retry(
            lambda: client.chat.completions.create(
                model=self.llm_model,
                temperature=0.0,
                max_tokens=resolved_max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        )
        content = (resp.choices[0].message.content or "").strip()
        usage = resp.usage
        p_tok = usage.prompt_tokens if usage else estimate_tokens(user_prompt)
        c_tok = usage.completion_tokens if usage else estimate_tokens(content)
        record_usage(
            "rag_generation",
            calls=1,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            is_local=self._is_local_url(self.openai_base_url),
        )
        return CompletionOutput(
            text=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )

    def _mock_grounded_answer(self, query: str, context_blocks: list[str]) -> str:
        """Deterministically synthesize a grounded answer solely from the supplied context."""
        if not context_blocks:
            return f"{ABSTAIN_PREFIX} No relevant documentation fragments were retrieved."

        q_tokens = set(tokenize_for_bm25(query))
        q_codes = {c.lower() for c in _CODE_TOKEN_RE.findall(query)}

        scored_lines: list[tuple[float, str]] = []
        for block in context_blocks:
            for raw_line in block.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or line.startswith("| ---"):
                    continue
                line_tokens = set(tokenize_for_bm25(line))
                overlap = len(q_tokens & line_tokens)
                code_hit = sum(1 for c in q_codes if c in line.lower())
                score = overlap + (code_hit * 5.0)
                if "step 5" in query.lower() and "step 5" in line.lower():
                    score += 6.0
                if score > 0:
                    scored_lines.append((score, line))

        scored_lines.sort(key=lambda item: item[0], reverse=True)
        if not scored_lines:
            # Weakly matched noise in context produces a low-grounding fallback answer
            snippet = context_blocks[0].strip().splitlines()[0][:180]
            return f"Based on retrieved notes: {snippet}"

        selected: list[str] = []
        seen: set[str] = set()
        for _, line in scored_lines[:3]:
            if line not in seen:
                seen.add(line)
                selected.append(line)
        return "Based on the enterprise documentation: " + " ".join(selected)

    @staticmethod
    def _parse_judge_json(raw: str, *, has_expected_answer: bool) -> float:
        cleaned = (raw or "").strip()
        if cleaned.startswith("```"):
            lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict) or "faithfulness" not in parsed:
            raise ValueError("Missing 'faithfulness' key in judge JSON")
        faith = float(parsed["faithfulness"])
        if math.isnan(faith) or math.isinf(faith):
            raise ValueError("Non-finite faithfulness score")
        faith = max(0.0, min(1.0, faith))

        if has_expected_answer and "answer_correctness" in parsed:
            corr = float(parsed["answer_correctness"])
            if math.isnan(corr) or math.isinf(corr):
                raise ValueError("Non-finite answer_correctness score")
            corr = max(0.0, min(1.0, corr))
            return max(0.0, min(1.0, (0.5 * faith) + (0.5 * corr)))
        return faith

    async def judge_faithfulness(
        self,
        query: str,
        answer: str,
        context_blocks: list[str],
        is_unanswerable: bool = False,
        abstained: bool = False,
        expected_answer: str | None = None,
    ) -> float:
        """Asynchronously score answer faithfulness (and expected_answer coverage in live mode)."""
        context_text = "\n\n".join(context_blocks)
        expected_text = (expected_answer or "").strip()
        est_prompt = (
            65
            + estimate_tokens(query)
            + estimate_tokens(context_text)
            + estimate_tokens(answer)
            + estimate_tokens(expected_text)
        )
        if self.mock_mode:
            check_budget_before_call(
                "faithfulness_judge",
                estimated_prompt_tokens=est_prompt,
                estimated_completion_tokens=18,
            )
            record_usage(
                "faithfulness_judge",
                calls=1,
                prompt_tokens=est_prompt,
                completion_tokens=18,
                is_local=True,
            )
            return self._mock_judge_faithfulness(
                query=query,
                answer=answer,
                context_blocks=context_blocks,
                is_unanswerable=is_unanswerable,
                abstained=abstained,
            )

        # Deterministic abstention gate BEFORE calling judge LLM:
        # prevents empty-context refusals on unanswerable queries from being mis-scored.
        if is_unanswerable:
            return 1.0 if abstained else 0.0
        if abstained:
            return 0.0
        if not context_blocks or not answer.strip():
            return 0.0

        check_budget_before_call(
            "faithfulness_judge",
            estimated_prompt_tokens=est_prompt,
            estimated_completion_tokens=48,
        )

        client = self._get_async_openai()
        has_expected = bool(expected_text)
        if has_expected:
            prompt = (
                "You are an independent RAG evaluation judge. Evaluate the Answer on two "
                "dimensions in [0.0, 1.0]:\n"
                "1) faithfulness: Decompose the Answer into factual claims and verify what "
                "fraction are strictly supported by the retrieved Context.\n"
                "2) answer_correctness: Verify whether the Answer actually answers the Query "
                "and covers the key facts, commands, or values in Expected Answer. An answer "
                "that is faithful to unrelated Context but misses the Question MUST receive a "
                "low answer_correctness score.\n"
                'Return strictly JSON: {"supported_claims": <int>, "total_claims": <int>, '
                '"faithfulness": <float>, "answer_correctness": <float>, "reason": <str>}.\n\n'
                f"Query: {query}\n"
                f"Expected Answer: {expected_text}\n"
                f"Context:\n{context_text}\n"
                f"Answer:\n{answer}"
            )
        else:
            prompt = (
                "You are an independent RAG evaluation judge. Decompose the Answer into factual "
                "claims and rate what fraction are strictly supported by the Context on a "
                "0.0 to 1.0 scale.\n"
                'Return strictly JSON: {"supported_claims": <int>, "total_claims": <int>, '
                '"faithfulness": <float>, "reason": <str>}.\n\n'
                f"Query: {query}\nContext:\n{context_text}\nAnswer:\n{answer}"
            )

        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        for attempt in range(2):
            resp = await self._arun_with_retry(
                lambda msgs=messages: client.chat.completions.create(
                    model=self.judge_llm_model,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=msgs,
                )
            )
            raw = resp.choices[0].message.content or ""
            usage = resp.usage
            record_usage(
                "faithfulness_judge",
                calls=1,
                prompt_tokens=usage.prompt_tokens if usage else est_prompt,
                completion_tokens=usage.completion_tokens if usage else estimate_tokens(raw),
                is_local=self._is_local_url(self.openai_base_url),
            )
            try:
                return self._parse_judge_json(raw, has_expected_answer=has_expected)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                with self._client_lock:
                    self.judge_parse_errors += 1
                record_judge_parse_error(1)
                logger.warning(
                    "Judge JSON parse failure (attempt %d/2, model=%s): %s; raw=%r",
                    attempt + 1,
                    self.judge_llm_model,
                    exc,
                    raw[:200],
                )
                if attempt == 0:
                    repair_keys = (
                        '{"faithfulness": <float>, "answer_correctness": <float>, "reason": <str>}'
                        if has_expected
                        else '{"faithfulness": <float>, "reason": <str>}'
                    )
                    messages = [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": (
                                "Your previous output was not valid JSON with required numeric "
                                f"fields. Return ONLY raw JSON matching {repair_keys}."
                            ),
                        },
                    ]
        return 0.0

    @staticmethod
    def _mock_judge_faithfulness(
        query: str,
        answer: str,
        context_blocks: list[str],
        is_unanswerable: bool,
        abstained: bool,
    ) -> float:
        """Deterministic faithfulness scorer aligned with abstention and context grounding."""
        if is_unanswerable:
            return 1.0 if abstained else 0.15
        if abstained:
            return 0.25
        if not context_blocks or not answer.strip():
            return 0.0

        ans_tokens = set(tokenize_for_bm25(answer))
        ctx_tokens = set(tokenize_for_bm25(" ".join(context_blocks)))
        q_tokens = set(tokenize_for_bm25(query))

        if not ans_tokens:
            return 0.0

        # Grounding ratio: fraction of answer tokens supported by retrieved context
        grounding_ratio = len(ans_tokens & ctx_tokens) / max(1, len(ans_tokens))
        # Relevance ratio: does the answer actually address query terms?
        query_coverage = len(ans_tokens & q_tokens) / max(1, len(q_tokens))

        # Penalize if specific error code in query is missing from answer
        q_codes = {c.lower() for c in _CODE_TOKEN_RE.findall(query)}
        code_penalty = 0.0
        if q_codes and not all(c in answer.lower() for c in q_codes):
            code_penalty = 0.35

        # Penalize if query asks for Step 5 / rollback and answer lacks Step 5 evidence
        step_penalty = 0.0
        if "step 5" in query.lower() and "step 5" not in answer.lower():
            step_penalty = 0.30

        # Penalize noisy multi-chunk distraction when irrelevant blocks crowd context
        block_relevances = [_mock_rerank_score(query, blk) for blk in context_blocks]
        low_rel_count = sum(1 for s in block_relevances if s < 0.35)
        noise_penalty = 0.06 * low_rel_count

        score = (0.55 * grounding_ratio) + (0.45 * min(1.0, query_coverage * 1.45))
        score = score - code_penalty - step_penalty - noise_penalty
        return round(max(0.0, min(1.0, score)), 4)

    def structured_chat(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Generic JSON-mode LLM call for real-mode multi-agent reasoning."""
        est_prompt = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        check_budget_before_call(
            "multi_agent_reasoning",
            estimated_prompt_tokens=est_prompt,
            estimated_completion_tokens=128,
        )
        if self.mock_mode:
            return {}
        client = self._get_sync_openai()
        resp = self._run_with_retry(
            lambda: client.chat.completions.create(
                model=self.llm_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        )
        raw = (resp.choices[0].message.content or "{}").strip()
        usage = resp.usage
        record_usage(
            "multi_agent_reasoning",
            calls=1,
            prompt_tokens=(
                usage.prompt_tokens
                if usage
                else estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
            ),
            completion_tokens=usage.completion_tokens if usage else estimate_tokens(raw),
            is_local=self._is_local_url(self.openai_base_url),
        )
        if raw.startswith("```"):
            lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
            raw = "\n".join(lines).strip()
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object from structured_chat")
        return parsed

    def examiner_structured_chat(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """JSON-mode LLM call for independent Blind Examiner Holdout generation."""
        est_prompt = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        check_budget_before_call(
            "holdout_examiner",
            estimated_prompt_tokens=est_prompt,
            estimated_completion_tokens=64,
        )
        if self.mock_mode:
            record_usage(
                "holdout_examiner",
                calls=1,
                prompt_tokens=est_prompt,
                completion_tokens=64,
                is_local=True,
            )
            return {}
        client = self._get_sync_openai()
        resp = self._run_with_retry(
            lambda: client.chat.completions.create(
                model=self.examiner_llm_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        )
        raw = (resp.choices[0].message.content or "{}").strip()
        usage = resp.usage
        record_usage(
            "holdout_examiner",
            calls=1,
            prompt_tokens=usage.prompt_tokens if usage else est_prompt,
            completion_tokens=usage.completion_tokens if usage else estimate_tokens(raw),
            is_local=self._is_local_url(self.openai_base_url),
        )
        if raw.startswith("```"):
            lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
            raw = "\n".join(lines).strip()
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object from examiner_structured_chat")
        return parsed


_DEFAULT_CLIENTS: dict[bool, ModelClients] = {}


def get_model_clients(mock_mode: bool | None = None) -> ModelClients:
    """Return a cached ModelClients instance for the active mode."""
    resolved = is_mock_mode() if mock_mode is None else mock_mode
    if resolved not in _DEFAULT_CLIENTS:
        _DEFAULT_CLIENTS[resolved] = ModelClients(mock_mode=resolved)
    return _DEFAULT_CLIENTS[resolved]
