"""Milestone 2 tests: knowledge base integrity, Dev/Holdout isolation, and 4-category coverage."""

from __future__ import annotations

import json
from pathlib import Path

from src.schemas.eval import EvalCategory, EvalSample

DOCS_DIR = Path("data/docs")
DEV_PATH = Path("data/eval_sets/dev.jsonl")
HOLDOUT_PATH = Path("data/eval_sets/holdout.jsonl")


def _load_jsonl(path: Path) -> list[EvalSample]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [EvalSample.model_validate(json.loads(line)) for line in lines]


def test_corpus_size_and_structure() -> None:
    md_files = sorted(DOCS_DIR.glob("*.md"))
    assert 20 <= len(md_files) <= 30

    # Verify enterprise docs include markdown tables and multi-step procedures
    tables_count = 0
    long_docs_count = 0
    for f in md_files:
        text = f.read_text(encoding="utf-8")
        assert text.startswith("# ")
        if "| --- |" in text:
            tables_count += 1
        if len(text) >= 1000:
            long_docs_count += 1

    assert tables_count >= 12
    assert long_docs_count >= 8


def test_dev_and_holdout_counts_and_non_overlap() -> None:
    dev = _load_jsonl(DEV_PATH)
    holdout = _load_jsonl(HOLDOUT_PATH)

    assert len(dev) == 30
    assert len(holdout) == 15

    dev_ids = {s.id for s in dev}
    holdout_ids = {s.id for s in holdout}
    assert len(dev_ids) == 30
    assert len(holdout_ids) == 15
    assert dev_ids.isdisjoint(holdout_ids)

    dev_queries = {s.query.strip().lower() for s in dev}
    holdout_queries = {s.query.strip().lower() for s in holdout}
    assert len(dev_queries) == 30
    assert len(holdout_queries) == 15
    assert dev_queries.isdisjoint(holdout_queries)


def test_all_expected_doc_ids_exist_and_categories_covered() -> None:
    available_doc_ids = {p.stem for p in DOCS_DIR.glob("*.md")}
    all_categories = set(EvalCategory)

    for split_path in (DEV_PATH, HOLDOUT_PATH):
        samples = _load_jsonl(split_path)
        seen_categories = {s.category for s in samples}
        assert seen_categories == all_categories

        for s in samples:
            if s.is_unanswerable:
                assert s.expected_doc_ids == []
                assert s.category == EvalCategory.UNANSWERABLE
            else:
                assert len(s.expected_doc_ids) >= 1
                for doc_id in s.expected_doc_ids:
                    assert doc_id in available_doc_ids, f"Missing doc {doc_id} for {s.id}"
