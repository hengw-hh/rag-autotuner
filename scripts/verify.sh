#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export MOCK_MODE="${MOCK_MODE:-true}"

echo "==> [1/4] Ruff static check"
uv run ruff check src tests scripts

echo "==> [2/4] Holdout isolation static defense check"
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

echo "==> [3/4] Secret & privacy leak static defense check"
uv run python - <<'PY'
from pathlib import Path
import re
import subprocess
import sys

secret_patterns = {
    "sk_api_key": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    "github_token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "bearer_token": re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}"),
    "win_user_path": re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+"),
    "unix_user_path": re.compile(r"(?:/Users/|/home/)[^/\s\"']+"),
}
allowed_placeholders = {
    "sk-your-api-key-here",
    "sk-your-rerank-key-here",
}

files_out = subprocess.check_output(
    ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
    text=True,
    encoding="utf-8",
)
tracked_out = subprocess.check_output(["git", "ls-files"], text=True, encoding="utf-8")

violations = []
for rel in tracked_out.splitlines():
    name = Path(rel).name
    if (name == ".env" or name.startswith(".env.")) and name != ".env.example":
        violations.append(f"Forbidden env file tracked by git: {rel}")

for rel in files_out.splitlines():
    if rel == "scripts/verify.sh":
        continue
    path = Path(rel)
    if not path.is_file() or path.suffix in {".sqlite", ".png", ".jpg", ".lock"}:
        continue
    text = path.read_text(encoding="utf-8", errors="ignore")
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_name, pat in secret_patterns.items():
            for match in pat.finditer(line):
                val = match.group(0)
                if val in allowed_placeholders or "<user>" in val:
                    continue
                violations.append(f"[{rule_name}] {rel}:{lineno}")

if violations:
    print("SECRET / PRIVACY LEAK DETECTED:", file=sys.stderr)
    for v in violations:
        print(f"  - {v}", file=sys.stderr)
    sys.exit(1)

print("Secret & privacy static defense check passed.")
PY

echo "==> [4/4] Pytest suite (MOCK_MODE=${MOCK_MODE})"
if [ "$#" -gt 0 ]; then
    uv run pytest "$@"
else
    uv run pytest
fi
