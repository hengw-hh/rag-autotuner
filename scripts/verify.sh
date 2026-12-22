#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export MOCK_MODE="${MOCK_MODE:-true}"

echo "==> [1/3] Ruff static check"
uv run ruff check src tests scripts

echo "==> [2/3] Holdout isolation static defense check"
uv run python - <<'PY'
import ast
from pathlib import Path
import re
import sys

forbidden_files = [
    Path("src/graph/tools.py"),
    Path("src/graph/arbitrator.py"),
    Path("src/graph/subgraphs/retrieval_specialist.py"),
    Path("src/graph/subgraphs/grounding_specialist.py"),
]
violations = []
pattern = re.compile(r"\bholdout\b", re.IGNORECASE)

for path in forbidden_files:
    if not path.exists():
        continue
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        code_part = line.split("#", 1)[0]
        if pattern.search(code_part):
            violations.append(f"{path}:{lineno}: {line.strip()}")

nodes_path = Path("src/graph/nodes.py")
if nodes_path.exists():
    source = nodes_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    protected_funcs = {
        "eval_baseline",
        "triage_bad_cases",
        "retrieval_specialist_node",
        "grounding_specialist_node",
        "budget_arbitrator",
        "fanout_experiments",
        "run_experiment",
        "decide_next",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in protected_funcs:
            segment = ast.get_source_segment(source, node) or ""
            for offset, line in enumerate(segment.splitlines()):
                code_part = line.split("#", 1)[0]
                if pattern.search(code_part):
                    violations.append(
                        f"{nodes_path}:{node.lineno + offset} ({node.name}): {line.strip()}"
                    )

if violations:
    print("HOLDOUT ISOLATION VIOLATION DETECTED:", file=sys.stderr)
    for v in violations:
        print(f"  - {v}", file=sys.stderr)
    sys.exit(1)

print("Holdout isolation static check passed.")
PY

echo "==> [3/3] Pytest suite (MOCK_MODE=${MOCK_MODE})"
if [ "$#" -gt 0 ]; then
    uv run pytest "$@"
else
    uv run pytest
fi
