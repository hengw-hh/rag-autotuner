"""Independent Blind Examiner Holdout generator supporting corpus-grounded and adversarial modes."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.rag_engine.clients import ModelClients
from src.schemas.eval import EvalCategory, EvalSample
from src.schemas.report import HoldoutProvenance
from src.targets.base import ExternalQuerySample

_CODE_RE = re.compile(r"\b[A-Z]{2,}_[A-Z0-9_]+\b")
_BACKTICK_RE = re.compile(r"`([^`\n]{2,48})`")
_STEP_LINE_RE = re.compile(r"^(Step\s+\d+[^\n]*)", re.IGNORECASE | re.MULTILINE)
_ASCII_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_.-]{3,32}\b")
_CJK_TERM_RE = re.compile(r"[\u4e00-\u9fff]{2,8}")
_WHITESPACE_RE = re.compile(r"\s+")

_COMMON_WORDS = {
    "this",
    "that",
    "with",
    "from",
    "when",
    "where",
    "which",
    "what",
    "after",
    "before",
    "during",
    "must",
    "should",
    "standard",
    "operating",
    "procedure",
    "overview",
    "scope",
    "default",
    "system",
    "service",
    "production",
    "enterprise",
    "documentation",
    "reference",
    "steps",
    "table",
    "parameter",
    "value",
    "baseline",
    "target",
    "owner",
    "immediate",
    "remediation",
    "cause",
    "root",
    "code",
    "codes",
    "http",
    "headers",
    "telemetry",
    "preconditions",
    "execution",
    "rollback",
    "algorithm",
    "manual",
}

_UNANSWERABLE_ANSWER = (
    "Information not found in the enterprise knowledge base; I cannot answer this question."
)

_HARD_NEGATIVE_TEMPLATES: tuple[str, ...] = (
    "In {topic} v9.4, what kernel sysctl tunes quantum-resistant handshake caching?",
    "How should SREs remediate {fake_code} during {topic} multi-cloud active-active failover?",
    "In the {topic} runbook, what automated chaos-draining command runs in Step 9?",
    "What HTTP/3 QUIC zero-RTT fallback timeout is configured for {topic} edge proxies?",
    "Which {topic} v8.2 feature flag enables WebAssembly filter hot-swapping for {fake_code}?",
    "How do operators configure hardware TPM attestation keys for {topic} v7.5 nodes?",
    "What GraphQL federation retry backoff is mandated when {fake_code} occurs in {topic}?",
    "In {topic} legacy v0.9, what undocumented XML schema validates cross-region replication?",
)

_ADVERSARIAL_PREFIXES: tuple[str, ...] = (
    "During an urgent on-call incident, ",
    "Quick operational check for our SRE team: ",
    "To verify runbook compliance before a release, ",
    "When troubleshooting a live production alert, ",
    "Could you confirm from internal engineering docs: ",
    "For an incident handoff summary, ",
)

_SYNONYM_SWAPS: tuple[tuple[str, str], ...] = (
    ("What causes", "What triggers"),
    ("how should we remediate", "what is the recommended fix for"),
    ("How do we mitigate", "What steps resolve"),
    ("What is the fix for", "How should engineers recover from"),
    ("How should operators clear", "What command sequence clears"),
    ("How do we remediate", "What operational action fixes"),
    ("What is the default", "What baseline value is configured for the"),
    ("Which response header", "What HTTP header"),
    ("What are the", "Please list the"),
    ("During ", "While executing "),
    ("In the ", "According to the "),
)


class CorpusDocument(BaseModel):
    """Normalized corpus document supplied to the Blind Examiner Holdout generator."""

    doc_id: str = Field(min_length=1)
    title: str = ""
    content: str = Field(min_length=1)
    doc_type: str = "doc"


def load_markdown_corpus(docs_dir: Path) -> list[CorpusDocument]:
    """Load all markdown files under docs_dir as deterministic CorpusDocument entries."""
    directory = Path(docs_dir)
    if not directory.exists():
        return []
    docs: list[CorpusDocument] = []
    for md_path in sorted(directory.glob("*.md")):
        content = md_path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        title = (
            lines[0].lstrip("#").strip()
            if lines and lines[0].startswith("#")
            else md_path.stem
        )
        docs.append(
            CorpusDocument(
                doc_id=md_path.stem,
                title=title,
                content=content,
                doc_type="markdown",
            )
        )
    return docs


def _normalize_query(query: str) -> str:
    return _WHITESPACE_RE.sub(" ", query.strip().lower())


def compute_holdout_fingerprint(queries: list[str]) -> str:
    """Compute a stable 16-char SHA-256 fingerprint over canonical Holdout queries."""
    canonical = json.dumps(
        [q.strip() for q in queries],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def save_holdout_snapshot(samples: list[dict[str, Any]], snapshot_path: Path) -> Path:
    """Write generated Holdout samples to an auditable JSONL snapshot file."""
    path = Path(snapshot_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(sample, ensure_ascii=False) for sample in samples]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _extract_codes(text: str) -> list[str]:
    return list(dict.fromkeys(_CODE_RE.findall(text)))


def _extract_salient_terms(doc: CorpusDocument, max_terms: int = 4) -> list[str]:
    combined = f"{doc.title}\n{doc.content}"
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = term.strip("`\"'.,:;()[]{}")
        if not cleaned or len(cleaned) < 2:
            return
        key = cleaned.lower()
        if key in seen or key in _COMMON_WORDS:
            return
        seen.add(key)
        terms.append(cleaned)

    for code in _CODE_RE.findall(combined):
        _add(code)
        if len(terms) >= max_terms:
            return terms

    for bt in _BACKTICK_RE.findall(combined):
        if " " not in bt.strip() and len(bt.strip()) <= 32:
            _add(bt.strip())
            if len(terms) >= max_terms:
                return terms

    for cjk in _CJK_TERM_RE.findall(combined):
        _add(cjk)
        if len(terms) >= max_terms:
            return terms

    for word in _ASCII_TERM_RE.findall(combined):
        if any(ch.isdigit() or ch in {"_", "-"} for ch in word) or word[0].isupper():
            _add(word)
            if len(terms) >= max_terms:
                return terms

    for word in _ASCII_TERM_RE.findall(combined):
        _add(word)
        if len(terms) >= max_terms:
            return terms

    return terms or [doc.doc_id]


def _extract_topic_noun(text: str) -> str:
    for cjk in _CJK_TERM_RE.findall(text):
        if len(cjk) >= 2:
            return cjk[:4]
    for word in re.findall(r"\b[A-Za-z]{4,18}\b", text):
        lw = word.lower()
        if lw not in _COMMON_WORDS and not word.isupper():
            return word
    return "Platform"


def _find_evidence_line(content: str, needle: str = "") -> str:
    lines = [
        ln.strip()
        for ln in content.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("| ---")
    ]
    if needle:
        low_needle = needle.lower()
        for ln in lines:
            if low_needle in ln.lower():
                return ln[:280]
    return lines[0][:280] if lines else content[:280]


def _extract_table_or_bullet_anchor(content: str, rng: random.Random) -> tuple[str, str]:
    candidates: list[tuple[str, str]] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("| ---"):
            continue
        if line.startswith("|"):
            cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
            if len(cells) >= 2 and cells[0].lower() not in {"code", "parameter", "tier", "metric"}:
                candidates.append((cells[0], line[:280]))
        elif line.startswith("- "):
            body = line[2:].strip()
            anchor = body.split(":", 1)[0].strip().strip("`")
            if anchor:
                candidates.append((anchor, body[:280]))
    if candidates:
        return rng.choice(candidates)
    bt_matches = _BACKTICK_RE.findall(content)
    if bt_matches:
        pick = rng.choice(bt_matches)
        return pick, _find_evidence_line(content, pick)
    line = _find_evidence_line(content)
    return _extract_topic_noun(line), line


def _build_unique_query(base_query: str, seen_norm: set[str], suffix_idx: int) -> str:
    candidate = base_query.strip()
    if _normalize_query(candidate) not in seen_norm:
        seen_norm.add(_normalize_query(candidate))
        return candidate
    for variant in range(suffix_idx, suffix_idx + 12):
        alt = f"{candidate.rstrip('?')} (audit check #{variant + 1})?"
        if _normalize_query(alt) not in seen_norm:
            seen_norm.add(_normalize_query(alt))
            return alt
    alt = f"{candidate.rstrip('?')} [{len(seen_norm)}]?"
    seen_norm.add(_normalize_query(alt))
    return alt


def _category_quotas(target_count: int) -> dict[EvalCategory, int]:
    total = max(4, int(target_count))
    unans = max(1, math.ceil(total * 0.25))
    positives = max(3, total - unans)
    base, rem = divmod(positives, 3)
    return {
        EvalCategory.TERMINOLOGY: base + (1 if rem > 0 else 0),
        EvalCategory.LONG_TABLE_SOP: base + (1 if rem > 1 else 0),
        EvalCategory.DISTRACTOR: base,
        EvalCategory.UNANSWERABLE: unans,
    }


def _extract_sliding_window_excerpt(content: str, max_chars: int = 1200) -> str:
    """Extract Head + Middle + Tail excerpts so long SOP tails (e.g. Step 5) are never clipped."""
    text = content.strip()
    if len(text) <= max_chars:
        return text
    sep = "\n...\n"
    usable = max(180, max_chars - (2 * len(sep)))
    head_len = usable // 3
    tail_len = usable // 3
    mid_len = usable - head_len - tail_len
    mid_start = max(head_len, (len(text) - mid_len) // 2)
    head = text[:head_len].rstrip()
    middle = text[mid_start : mid_start + mid_len].strip()
    tail = text[-tail_len:].lstrip()
    return f"{head}{sep}{middle}{sep}{tail}"


def _build_corpus_prompt(
    sampled_docs: list[CorpusDocument],
    quotas: dict[EvalCategory, int],
    dev_queries_sample: list[str],
) -> tuple[str, str]:
    system_prompt = (
        "You are an independent Blind Examiner designing unseen evaluation questions for a RAG "
        "system. Generate strictly grounded questions from the provided corpus excerpts "
        "(including late-document SOP steps and tables) plus realistic in-domain hard-negative "
        "unanswerable questions (using near-synonym technical terms, non-existent error codes, "
        "or out-of-bounds version numbers not present in the corpus). "
        "Never copy or paraphrase any query in forbidden_dev_queries. "
        'Return strictly JSON: {"samples": [{"query": str, "expected_doc_ids": [str], '
        '"expected_answer": str, "is_unanswerable": bool, '
        '"category": "terminology"|"long_table_sop"|"distractor"|"unanswerable"}]}.'
    )
    user_payload = {
        "target_quotas": {cat.value: count for cat, count in quotas.items()},
        "forbidden_dev_queries": dev_queries_sample[:25],
        "corpus_excerpts": [
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "content": _extract_sliding_window_excerpt(d.content, max_chars=1200),
            }
            for d in sampled_docs[:14]
        ],
    }
    return system_prompt, json.dumps(user_payload, ensure_ascii=False)


def _parse_llm_eval_samples(
    raw_resp: dict[str, Any],
    *,
    valid_doc_ids: set[str],
    seen_norm: set[str],
    prefix: str,
    target_count: int,
) -> list[EvalSample]:
    raw_items = raw_resp.get("samples")
    if not isinstance(raw_items, list):
        return []
    parsed: list[EvalSample] = []
    valid_categories = {c.value: c for c in EvalCategory}
    for item in raw_items:
        if len(parsed) >= target_count:
            break
        if not isinstance(item, dict):
            continue
        query = str(item.get("query", "")).strip()
        if not query or _normalize_query(query) in seen_norm:
            continue
        is_unans = bool(item.get("is_unanswerable", False))
        raw_cat = str(item.get("category", "")).strip().lower()
        if is_unans or raw_cat == EvalCategory.UNANSWERABLE.value:
            is_unans = True
            cat = EvalCategory.UNANSWERABLE
            doc_ids: list[str] = []
            answer = str(item.get("expected_answer", "")).strip() or _UNANSWERABLE_ANSWER
        else:
            cat = valid_categories.get(raw_cat, EvalCategory.TERMINOLOGY)
            if cat == EvalCategory.UNANSWERABLE:
                cat = EvalCategory.TERMINOLOGY
            raw_ids = item.get("expected_doc_ids") or []
            if not isinstance(raw_ids, list):
                continue
            doc_ids = [str(d) for d in raw_ids if str(d) in valid_doc_ids]
            if not doc_ids:
                continue
            answer = (
                str(item.get("expected_answer", "")).strip()
                or f"Grounded in documentation ({', '.join(doc_ids)})."
            )
        seen_norm.add(_normalize_query(query))
        parsed.append(
            EvalSample(
                id=f"{prefix}-{len(parsed) + 1:03d}",
                query=query,
                expected_doc_ids=doc_ids,
                expected_answer=answer,
                is_unanswerable=is_unans,
                category=cat,
            )
        )
    return parsed


def _synthesize_corpus_sample(
    doc: CorpusDocument,
    category: EvalCategory,
    rng: random.Random,
    seen_norm: set[str],
    idx: int,
) -> EvalSample:
    if category == EvalCategory.TERMINOLOGY:
        codes = _extract_codes(doc.content)
        if codes:
            code = rng.choice(codes)
            answer = _find_evidence_line(doc.content, code)
            query = _build_unique_query(
                f"In {doc.title}, what causes {code} and what immediate remediation is required?",
                seen_norm,
                idx,
            )
        else:
            terms = _extract_salient_terms(doc, max_terms=2)
            term = terms[0]
            answer = _find_evidence_line(doc.content, term)
            query = _build_unique_query(
                f"In {doc.title}, what operational details and fix apply to {term}?",
                seen_norm,
                idx,
            )
        return EvalSample(
            id=f"llm-corpus-{idx:03d}",
            query=query,
            expected_doc_ids=[doc.doc_id],
            expected_answer=answer,
            is_unanswerable=False,
            category=EvalCategory.TERMINOLOGY,
        )

    if category == EvalCategory.LONG_TABLE_SOP:
        step_lines = _STEP_LINE_RE.findall(doc.content)
        if step_lines:
            chosen = rng.choice(step_lines)
            step_header = chosen.split(":", 1)[0].strip()
            query = _build_unique_query(
                f"According to {doc.title}, what exact action and safeguard are required in "
                f"{step_header}?",
                seen_norm,
                idx,
            )
            answer = chosen[:280]
        else:
            anchor, answer = _extract_table_or_bullet_anchor(doc.content, rng)
            query = _build_unique_query(
                f"In the {doc.title} procedure, what setting or step governs {anchor}?",
                seen_norm,
                idx,
            )
        return EvalSample(
            id=f"llm-corpus-{idx:03d}",
            query=query,
            expected_doc_ids=[doc.doc_id],
            expected_answer=answer,
            is_unanswerable=False,
            category=EvalCategory.LONG_TABLE_SOP,
        )

    # EvalCategory.DISTRACTOR
    anchor, answer = _extract_table_or_bullet_anchor(doc.content, rng)
    query = _build_unique_query(
        f"Specifically for {doc.title}, what value or behavior is defined for {anchor}?",
        seen_norm,
        idx,
    )
    return EvalSample(
        id=f"llm-corpus-{idx:03d}",
        query=query,
        expected_doc_ids=[doc.doc_id],
        expected_answer=answer,
        is_unanswerable=False,
        category=EvalCategory.DISTRACTOR,
    )


def _fabricate_nonexistent_code(
    existing_codes: set[str],
    rng: random.Random,
    idx: int,
) -> str:
    """Create a domain-plausible error code guaranteed not to exist in existing_codes."""
    prefixes: list[str] = []
    for code in sorted(existing_codes):
        parts = code.split("_")
        if len(parts) >= 2:
            pref = "_".join(parts[:-1])
            if pref not in prefixes:
                prefixes.append(pref)
    if not prefixes:
        prefixes = ["ERR_SYS", "ERR_NET", "ERR_AUTH", "ERR_SYNC"]
    existing_upper = {c.upper() for c in existing_codes}
    for attempt in range(24):
        pref = prefixes[(idx + attempt) % len(prefixes)]
        num = 9000 + ((idx * 137 + rng.randint(10, 899) + attempt * 17) % 989)
        candidate = f"{pref}_{num}"
        if candidate.upper() not in existing_upper:
            return candidate
    return f"ERR_UNDEF_{9900 + (idx % 99)}"


def _synthesize_hard_negative_query(
    topics: list[str],
    rng: random.Random,
    seen_norm: set[str],
    idx: int,
    *,
    existing_codes: set[str] | None = None,
) -> str:
    topic = topics[idx % len(topics)] if topics else "Platform"
    fake_code = _fabricate_nonexistent_code(existing_codes or set(), rng, idx)
    n_tpl = len(_HARD_NEGATIVE_TEMPLATES)
    template = _HARD_NEGATIVE_TEMPLATES[(idx + rng.randint(0, n_tpl - 1)) % n_tpl]
    return _build_unique_query(
        template.format(topic=topic, fake_code=fake_code),
        seen_norm,
        idx,
    )


def generate_corpus_holdout(
    corpus: list[CorpusDocument],
    *,
    dev_queries: set[str],
    clients: ModelClients,
    target_count: int = 12,
    seed: int = 42,
    snapshot_path: Path | None = None,
) -> tuple[list[EvalSample], HoldoutProvenance]:
    """Generate corpus-grounded blind Holdout EvalSamples using the Blind Examiner."""
    if not corpus:
        raise ValueError("Cannot generate corpus Holdout from an empty corpus.")

    ordered = sorted(corpus, key=lambda d: d.doc_id)
    rng = random.Random(seed)
    shuffled = list(ordered)
    rng.shuffle(shuffled)

    valid_doc_ids = {d.doc_id for d in ordered}
    seen_norm = {_normalize_query(q) for q in dev_queries}
    quotas = _category_quotas(target_count)
    total_target = sum(quotas.values())

    system_prompt, user_prompt = _build_corpus_prompt(shuffled, quotas, sorted(dev_queries))
    notes_parts: list[str] = []
    llm_samples: list[EvalSample] = []

    try:
        llm_raw = clients.examiner_structured_chat(system_prompt, user_prompt)
        if not clients.mock_mode:
            llm_samples = _parse_llm_eval_samples(
                llm_raw,
                valid_doc_ids=valid_doc_ids,
                seen_norm=seen_norm,
                prefix="llm-corpus",
                target_count=total_target,
            )
            if len(llm_samples) < total_target:
                notes_parts.append(
                    f"Examiner LLM produced {len(llm_samples)}/{total_target} valid samples; "
                    "supplemented deterministically from corpus."
                )
            else:
                notes_parts.append("Generated via independent Examiner LLM from corpus excerpts.")
        else:
            notes_parts.append("Deterministic offline corpus-grounded examiner synthesis.")
    except Exception as exc:
        notes_parts.append(
            f"Examiner LLM failed ({exc.__class__.__name__}); fell back to deterministic "
            "corpus synthesis."
        )

    samples: list[EvalSample] = list(llm_samples)

    # Partition shuffled docs into category-aligned pools with full-corpus fallback
    sop_docs = [
        d for d in shuffled if "sop" in d.title.lower() or bool(_STEP_LINE_RE.search(d.content))
    ]
    sop_ids = {d.doc_id for d in sop_docs}
    term_docs = [
        d for d in shuffled if d.doc_id not in sop_ids and bool(_extract_codes(d.content))
    ]
    term_ids = {d.doc_id for d in term_docs}
    dist_docs = [d for d in shuffled if d.doc_id not in sop_ids and d.doc_id not in term_ids]

    pools: dict[EvalCategory, list[CorpusDocument]] = {
        EvalCategory.TERMINOLOGY: term_docs or shuffled,
        EvalCategory.LONG_TABLE_SOP: sop_docs or shuffled,
        EvalCategory.DISTRACTOR: dist_docs or shuffled,
    }
    topics = list(dict.fromkeys(_extract_topic_noun(d.title or d.content) for d in shuffled))
    corpus_codes = {code for d in shuffled for code in _extract_codes(d.content)}

    counts = {cat: sum(1 for s in samples if s.category == cat) for cat in EvalCategory}
    cat_order = [
        EvalCategory.TERMINOLOGY,
        EvalCategory.LONG_TABLE_SOP,
        EvalCategory.DISTRACTOR,
        EvalCategory.UNANSWERABLE,
    ]
    pool_cursors = {cat: 0 for cat in pools}

    for cat in cat_order:
        needed = max(0, quotas[cat] - counts[cat])
        for _ in range(needed):
            idx = len(samples) + 1
            if cat == EvalCategory.UNANSWERABLE:
                q = _synthesize_hard_negative_query(
                    topics,
                    rng,
                    seen_norm,
                    idx,
                    existing_codes=corpus_codes,
                )
                samples.append(
                    EvalSample(
                        id=f"llm-corpus-{idx:03d}",
                        query=q,
                        expected_doc_ids=[],
                        expected_answer=_UNANSWERABLE_ANSWER,
                        is_unanswerable=True,
                        category=EvalCategory.UNANSWERABLE,
                    )
                )
            else:
                pool = pools[cat]
                doc = pool[pool_cursors[cat] % len(pool)]
                pool_cursors[cat] += 1
                samples.append(_synthesize_corpus_sample(doc, cat, rng, seen_norm, idx))
            counts[cat] += 1

    # Re-number cleanly and keep exact target count if LLM exceeded one category
    final_samples = [
        s.model_copy(update={"id": f"llm-corpus-{i:03d}"})
        for i, s in enumerate(samples, start=1)
    ]

    snap_str: str | None = None
    if snapshot_path is not None:
        saved = save_holdout_snapshot(
            [s.model_dump(mode="json") for s in final_samples],
            snapshot_path,
        )
        snap_str = str(saved)

    provenance = HoldoutProvenance(
        mode="llm_corpus",
        examiner_model="deterministic_mock" if clients.mock_mode else clients.examiner_llm_model,
        sample_count=len(final_samples),
        unanswerable_count=sum(1 for s in final_samples if s.is_unanswerable),
        fingerprint=compute_holdout_fingerprint([s.query for s in final_samples]),
        generated_at=datetime.now(UTC).isoformat(),
        snapshot_path=snap_str,
        notes=" ".join(notes_parts).strip(),
    )
    return final_samples, provenance


def _adversarial_reformulate(query: str, rng: random.Random, seen_norm: set[str], idx: int) -> str:
    rephrased = query.strip()
    swapped = False
    for old, new in _SYNONYM_SWAPS:
        if old in rephrased:
            rephrased = rephrased.replace(old, new, 1)
            swapped = True
            break
    if not swapped:
        n_pref = len(_ADVERSARIAL_PREFIXES)
        prefix = _ADVERSARIAL_PREFIXES[(idx + rng.randint(0, n_pref - 1)) % n_pref]
        if rephrased and rephrased[0].isupper() and not rephrased[:2].isupper():
            body = rephrased[0].lower() + rephrased[1:]
        else:
            body = rephrased
        rephrased = f"{prefix}{body}"
    return _build_unique_query(rephrased, seen_norm, idx)


def generate_adversarial_holdout(
    dev_samples: list[EvalSample],
    *,
    clients: ModelClients,
    target_count: int = 12,
    seed: int = 42,
    snapshot_path: Path | None = None,
) -> tuple[list[EvalSample], HoldoutProvenance]:
    """Generate black-box adversarial Holdout samples from Dev domain without corpus access."""
    if not dev_samples:
        raise ValueError("Cannot generate adversarial Holdout from empty dev_samples.")

    rng = random.Random(seed)
    seen_norm = {_normalize_query(s.query) for s in dev_samples}
    positives = [s for s in dev_samples if not s.is_unanswerable and s.expected_doc_ids]
    if not positives:
        raise ValueError(
            "Adversarial Holdout generation requires at least one positive Dev sample."
        )

    valid_doc_ids = {doc_id for s in positives for doc_id in s.expected_doc_ids}
    total_target = max(4, int(target_count))
    unans_target = max(1, math.ceil(total_target * 0.25))
    pos_target = total_target - unans_target

    shuffled_pos = sorted(positives, key=lambda s: s.id)
    rng.shuffle(shuffled_pos)

    system_prompt = (
        "You are an independent Blind Examiner creating an adversarial black-box Holdout set. "
        "Rewrite positive Dev queries into realistic colloquial/reframed variants preserving exact "
        "expected_doc_ids, and synthesize hard-negative unanswerable queries mixing Dev domain "
        "vocabulary with unsupported policy/SLA/billing topics. "
        "Never repeat any original Dev query. "
        'Return strictly JSON: {"samples": [{"query": str, "expected_doc_ids": [str], '
        '"expected_answer": str, "is_unanswerable": bool, '
        '"category": "terminology"|"long_table_sop"|"distractor"|"unanswerable"}]}.'
    )
    user_prompt = json.dumps(
        {
            "positive_target": pos_target,
            "unanswerable_target": unans_target,
            "dev_samples": [
                {
                    "query": s.query,
                    "expected_doc_ids": s.expected_doc_ids,
                    "category": s.category.value,
                }
                for s in shuffled_pos[:16]
            ],
        },
        ensure_ascii=False,
    )

    notes_parts: list[str] = []
    llm_samples: list[EvalSample] = []
    try:
        llm_raw = clients.examiner_structured_chat(system_prompt, user_prompt)
        if not clients.mock_mode:
            llm_samples = _parse_llm_eval_samples(
                llm_raw,
                valid_doc_ids=valid_doc_ids,
                seen_norm=seen_norm,
                prefix="llm-adv",
                target_count=total_target,
            )
            if len(llm_samples) < total_target:
                notes_parts.append(
                    f"Examiner LLM produced {len(llm_samples)}/{total_target} valid adversarial "
                    "samples; supplemented deterministically."
                )
            else:
                notes_parts.append("Generated via independent Examiner LLM in adversarial mode.")
        else:
            notes_parts.append("Deterministic offline adversarial examiner synthesis.")
    except Exception as exc:
        notes_parts.append(
            f"Examiner LLM failed ({exc.__class__.__name__}); fell back to deterministic "
            "adversarial synthesis."
        )

    samples: list[EvalSample] = list(llm_samples)
    cur_pos = sum(1 for s in samples if not s.is_unanswerable)
    cur_unans = sum(1 for s in samples if s.is_unanswerable)

    cursor = 0
    while cur_pos < pos_target:
        src = shuffled_pos[cursor % len(shuffled_pos)]
        cursor += 1
        idx = len(samples) + 1
        adv_q = _adversarial_reformulate(src.query, rng, seen_norm, idx)
        samples.append(
            EvalSample(
                id=f"llm-adv-{idx:03d}",
                query=adv_q,
                expected_doc_ids=list(src.expected_doc_ids),
                expected_answer=src.expected_answer,
                is_unanswerable=False,
                category=src.category,
            )
        )
        cur_pos += 1

    topics = list(dict.fromkeys(_extract_topic_noun(s.query) for s in shuffled_pos))
    dev_codes = {code for s in shuffled_pos for code in _extract_codes(s.query)}
    while cur_unans < unans_target:
        idx = len(samples) + 1
        neg_q = _synthesize_hard_negative_query(
            topics,
            rng,
            seen_norm,
            idx,
            existing_codes=dev_codes,
        )
        samples.append(
            EvalSample(
                id=f"llm-adv-{idx:03d}",
                query=neg_q,
                expected_doc_ids=[],
                expected_answer=_UNANSWERABLE_ANSWER,
                is_unanswerable=True,
                category=EvalCategory.UNANSWERABLE,
            )
        )
        cur_unans += 1

    final_samples = [
        s.model_copy(update={"id": f"llm-adv-{i:03d}"})
        for i, s in enumerate(samples, start=1)
    ]

    snap_str: str | None = None
    if snapshot_path is not None:
        saved = save_holdout_snapshot(
            [s.model_dump(mode="json") for s in final_samples],
            snapshot_path,
        )
        snap_str = str(saved)

    provenance = HoldoutProvenance(
        mode="llm_adversarial",
        examiner_model="deterministic_mock" if clients.mock_mode else clients.examiner_llm_model,
        sample_count=len(final_samples),
        unanswerable_count=sum(1 for s in final_samples if s.is_unanswerable),
        fingerprint=compute_holdout_fingerprint([s.query for s in final_samples]),
        generated_at=datetime.now(UTC).isoformat(),
        snapshot_path=snap_str,
        notes=" ".join(notes_parts).strip(),
    )
    return final_samples, provenance


def _parse_llm_external_samples(
    raw_resp: dict[str, Any],
    *,
    valid_doc_ids: set[str] | None,
    seen_norm: set[str],
    prefix: str,
    target_count: int,
) -> list[ExternalQuerySample]:
    raw_items = raw_resp.get("samples")
    if not isinstance(raw_items, list):
        return []
    parsed: list[ExternalQuerySample] = []
    for item in raw_items:
        if len(parsed) >= target_count:
            break
        if not isinstance(item, dict):
            continue
        query = str(item.get("query", "")).strip()
        if not query or _normalize_query(query) in seen_norm:
            continue
        raw_cat = str(item.get("category", "")).strip().lower()
        is_neg = bool(item.get("is_unanswerable", False)) or raw_cat in {
            "negative",
            "unanswerable",
        }
        if is_neg:
            seen_norm.add(_normalize_query(query))
            parsed.append(
                ExternalQuerySample(
                    id=f"{prefix}-{len(parsed) + 1:03d}",
                    category="negative",
                    query=query,
                    expected_terms=[],
                    expected_doc_ids=[],
                    split="holdout",
                )
            )
            continue

        terms = [str(t).strip() for t in (item.get("expected_terms") or []) if str(t).strip()]
        raw_docs = [str(d).strip() for d in (item.get("expected_doc_ids") or []) if str(d).strip()]
        if valid_doc_ids is not None:
            raw_docs = [d for d in raw_docs if d in valid_doc_ids]
        if not terms and not raw_docs:
            continue
        seen_norm.add(_normalize_query(query))
        parsed.append(
            ExternalQuerySample(
                id=f"{prefix}-{len(parsed) + 1:03d}",
                category="positive",
                query=query,
                expected_terms=terms,
                expected_doc_ids=raw_docs,
                split="holdout",
            )
        )
    return parsed


def generate_external_corpus_holdout(
    corpus: list[CorpusDocument],
    *,
    dev_samples: list[ExternalQuerySample],
    clients: ModelClients,
    target_count: int = 12,
    seed: int = 42,
    snapshot_path: Path | None = None,
) -> tuple[list[ExternalQuerySample], HoldoutProvenance]:
    """Generate corpus-grounded blind Holdout ExternalQuerySample items for external targets."""
    if not corpus:
        raise ValueError("Cannot generate external corpus Holdout from an empty corpus.")

    ordered = sorted(corpus, key=lambda d: d.doc_id)
    rng = random.Random(seed)
    shuffled = list(ordered)
    rng.shuffle(shuffled)

    valid_doc_ids = {d.doc_id for d in ordered}
    seen_norm = {_normalize_query(s.query) for s in dev_samples}
    total_target = max(4, int(target_count))
    neg_target = max(1, math.ceil(total_target * 0.25))
    pos_target = total_target - neg_target

    system_prompt = (
        "You are an independent Blind Examiner generating unseen Holdout queries for an external "
        "RAG system. Produce grounded positive queries (with expected_terms and expected_doc_ids "
        "present in the corpus) and hard-negative queries (category='negative'). Never repeat any "
        "forbidden Dev query. Return strictly JSON: "
        '{"samples": [{"query": str, "category": "positive"|"negative", '
        '"expected_terms": [str], "expected_doc_ids": [str]}]}.'
    )
    user_prompt = json.dumps(
        {
            "positive_target": pos_target,
            "negative_target": neg_target,
            "forbidden_dev_queries": [s.query for s in dev_samples[:25]],
            "corpus_excerpts": [
                {
                    "doc_id": d.doc_id,
                    "title": d.title,
                    "content": _extract_sliding_window_excerpt(d.content, max_chars=1200),
                }
                for d in shuffled[:14]
            ],
        },
        ensure_ascii=False,
    )

    notes_parts: list[str] = []
    llm_samples: list[ExternalQuerySample] = []
    try:
        llm_raw = clients.examiner_structured_chat(system_prompt, user_prompt)
        if not clients.mock_mode:
            llm_samples = _parse_llm_external_samples(
                llm_raw,
                valid_doc_ids=valid_doc_ids,
                seen_norm=seen_norm,
                prefix="ext-corpus",
                target_count=total_target,
            )
            if len(llm_samples) < total_target:
                notes_parts.append(
                    f"Examiner LLM produced {len(llm_samples)}/{total_target} valid external "
                    "samples; supplemented deterministically from corpus."
                )
            else:
                notes_parts.append(
                    "Generated via independent Examiner LLM from external target corpus."
                )
        else:
            notes_parts.append("Deterministic offline external corpus-grounded examiner synthesis.")
    except Exception as exc:
        notes_parts.append(
            f"Examiner LLM failed ({exc.__class__.__name__}); fell back to deterministic "
            "external corpus synthesis."
        )

    samples: list[ExternalQuerySample] = list(llm_samples)
    cur_pos = sum(1 for s in samples if s.category == "positive")
    cur_neg = sum(1 for s in samples if s.category == "negative")

    cursor = 0
    while cur_pos < pos_target:
        doc = shuffled[cursor % len(shuffled)]
        cursor += 1
        idx = len(samples) + 1
        terms = _extract_salient_terms(doc, max_terms=3)
        anchor = terms[0]
        title_label = doc.title or doc.doc_id
        if _CJK_TERM_RE.search(title_label):
            raw_q = f"关于「{title_label}」中提到的 {anchor}，具体细节与要求是什么？"
        else:
            raw_q = f"In {title_label}, what details or remediation apply to {anchor}?"
        q = _build_unique_query(raw_q, seen_norm, idx)
        samples.append(
            ExternalQuerySample(
                id=f"ext-corpus-{idx:03d}",
                category="positive",
                query=q,
                expected_terms=terms,
                expected_doc_ids=[doc.doc_id],
                split="holdout",
            )
        )
        cur_pos += 1

    topics = list(dict.fromkeys(_extract_topic_noun(d.title or d.content) for d in shuffled))
    ext_corpus_codes = {code for d in shuffled for code in _extract_codes(d.content)}
    while cur_neg < neg_target:
        idx = len(samples) + 1
        neg_q = _synthesize_hard_negative_query(
            topics,
            rng,
            seen_norm,
            idx,
            existing_codes=ext_corpus_codes,
        )
        samples.append(
            ExternalQuerySample(
                id=f"ext-corpus-{idx:03d}",
                category="negative",
                query=neg_q,
                expected_terms=[],
                expected_doc_ids=[],
                split="holdout",
            )
        )
        cur_neg += 1

    final_samples = [
        s.model_copy(update={"id": f"ext-corpus-{i:03d}", "split": "holdout"})
        for i, s in enumerate(samples, start=1)
    ]

    snap_str: str | None = None
    if snapshot_path is not None:
        saved = save_holdout_snapshot(
            [s.model_dump(mode="json") for s in final_samples],
            snapshot_path,
        )
        snap_str = str(saved)

    provenance = HoldoutProvenance(
        mode="llm_corpus",
        examiner_model="deterministic_mock" if clients.mock_mode else clients.examiner_llm_model,
        sample_count=len(final_samples),
        unanswerable_count=sum(1 for s in final_samples if s.category == "negative"),
        fingerprint=compute_holdout_fingerprint([s.query for s in final_samples]),
        generated_at=datetime.now(UTC).isoformat(),
        snapshot_path=snap_str,
        notes=" ".join(notes_parts).strip(),
    )
    return final_samples, provenance


def generate_external_adversarial_holdout(
    dev_samples: list[ExternalQuerySample],
    *,
    clients: ModelClients,
    target_count: int = 12,
    seed: int = 42,
    snapshot_path: Path | None = None,
) -> tuple[list[ExternalQuerySample], HoldoutProvenance]:
    """Generate black-box adversarial Holdout ExternalQuerySample items without corpus access."""
    if not dev_samples:
        raise ValueError("Cannot generate external adversarial Holdout from empty dev_samples.")

    rng = random.Random(seed)
    seen_norm = {_normalize_query(s.query) for s in dev_samples}
    positives = [s for s in dev_samples if s.category == "positive"]
    if not positives:
        raise ValueError(
            "External adversarial Holdout generation requires at least one positive Dev sample."
        )

    total_target = max(4, int(target_count))
    neg_target = max(1, math.ceil(total_target * 0.25))
    pos_target = total_target - neg_target

    shuffled_pos = sorted(positives, key=lambda s: s.id)
    rng.shuffle(shuffled_pos)

    system_prompt = (
        "You are an independent Blind Examiner building a black-box adversarial Holdout set for "
        "an external RAG service. Rephrase positive Dev queries while preserving expected_terms "
        "and expected_doc_ids, and synthesize hard-negative out-of-scope queries. Never repeat "
        'any Dev query. Return strictly JSON: {"samples": [{"query": str, '
        '"category": "positive"|"negative", "expected_terms": [str], "expected_doc_ids": [str]}]}.'
    )
    user_prompt = json.dumps(
        {
            "positive_target": pos_target,
            "negative_target": neg_target,
            "dev_samples": [
                {
                    "query": s.query,
                    "expected_terms": s.expected_terms,
                    "expected_doc_ids": s.expected_doc_ids,
                }
                for s in shuffled_pos[:16]
            ],
        },
        ensure_ascii=False,
    )

    notes_parts: list[str] = []
    llm_samples: list[ExternalQuerySample] = []
    try:
        llm_raw = clients.examiner_structured_chat(system_prompt, user_prompt)
        if not clients.mock_mode:
            llm_samples = _parse_llm_external_samples(
                llm_raw,
                valid_doc_ids=None,
                seen_norm=seen_norm,
                prefix="ext-adv",
                target_count=total_target,
            )
            if len(llm_samples) < total_target:
                notes_parts.append(
                    f"Examiner LLM produced {len(llm_samples)}/{total_target} valid external "
                    "adversarial samples; supplemented deterministically."
                )
            else:
                notes_parts.append(
                    "Generated via independent Examiner LLM in external adversarial mode."
                )
        else:
            notes_parts.append("Deterministic offline external adversarial examiner synthesis.")
    except Exception as exc:
        notes_parts.append(
            f"Examiner LLM failed ({exc.__class__.__name__}); fell back to deterministic "
            "external adversarial synthesis."
        )

    samples: list[ExternalQuerySample] = list(llm_samples)
    cur_pos = sum(1 for s in samples if s.category == "positive")
    cur_neg = sum(1 for s in samples if s.category == "negative")

    cjk_prefixes = ("请问在知识库记录中，", "核查一下相关设定：", "能确认一下吗，")
    cursor = 0
    while cur_pos < pos_target:
        src = shuffled_pos[cursor % len(shuffled_pos)]
        cursor += 1
        idx = len(samples) + 1
        if _CJK_TERM_RE.search(src.query):
            pref = cjk_prefixes[(idx + rng.randint(0, len(cjk_prefixes) - 1)) % len(cjk_prefixes)]
            adv_q = _build_unique_query(f"{pref}{src.query}", seen_norm, idx)
        else:
            adv_q = _adversarial_reformulate(src.query, rng, seen_norm, idx)
        samples.append(
            ExternalQuerySample(
                id=f"ext-adv-{idx:03d}",
                category="positive",
                query=adv_q,
                expected_terms=list(src.expected_terms),
                expected_doc_ids=list(src.expected_doc_ids),
                split="holdout",
            )
        )
        cur_pos += 1

    topics = list(dict.fromkeys(_extract_topic_noun(s.query) for s in shuffled_pos))
    ext_dev_codes = {code for s in shuffled_pos for code in _extract_codes(s.query)}
    while cur_neg < neg_target:
        idx = len(samples) + 1
        neg_q = _synthesize_hard_negative_query(
            topics,
            rng,
            seen_norm,
            idx,
            existing_codes=ext_dev_codes,
        )
        samples.append(
            ExternalQuerySample(
                id=f"ext-adv-{idx:03d}",
                category="negative",
                query=neg_q,
                expected_terms=[],
                expected_doc_ids=[],
                split="holdout",
            )
        )
        cur_neg += 1

    final_samples = [
        s.model_copy(update={"id": f"ext-adv-{i:03d}", "split": "holdout"})
        for i, s in enumerate(samples, start=1)
    ]

    snap_str: str | None = None
    if snapshot_path is not None:
        saved = save_holdout_snapshot(
            [s.model_dump(mode="json") for s in final_samples],
            snapshot_path,
        )
        snap_str = str(saved)

    provenance = HoldoutProvenance(
        mode="llm_adversarial",
        examiner_model="deterministic_mock" if clients.mock_mode else clients.examiner_llm_model,
        sample_count=len(final_samples),
        unanswerable_count=sum(1 for s in final_samples if s.category == "negative"),
        fingerprint=compute_holdout_fingerprint([s.query for s in final_samples]),
        generated_at=datetime.now(UTC).isoformat(),
        snapshot_path=snap_str,
        notes=" ".join(notes_parts).strip(),
    )
    return final_samples, provenance
