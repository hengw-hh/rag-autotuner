"""Schema-driven dynamic parameter space definitions, sanitization, and candidate generation."""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

ParamType = Literal["int", "float", "bool", "enum"]
ParamDomain = Literal["retrieval", "grounding", "general"]


def _clean_float(val: float) -> float:
    rounded = round(float(val), 4)
    return 0.0 if abs(rounded) < 1e-9 else rounded


class ParamSpec(BaseModel):
    """Single tunable (or non-hot advisory) parameter declared by a RAG target."""

    name: str = Field(min_length=1)
    type: ParamType
    default: Any
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    choices: list[Any] = Field(default_factory=list)
    domain: ParamDomain = "general"
    hot_applicable: bool = True
    description: str = ""

    @model_validator(mode="after")
    def validate_bounds_and_choices(self) -> ParamSpec:
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(
                f"ParamSpec '{self.name}': min_value ({self.min_value}) > "
                f"max_value ({self.max_value})"
            )
        if self.type == "enum" and not self.choices:
            raise ValueError(f"ParamSpec '{self.name}': enum type requires non-empty choices")
        if self.step is not None and self.step <= 0:
            raise ValueError(f"ParamSpec '{self.name}': step ({self.step}) must be > 0")
        return self

    def coerce_value(self, raw: Any) -> Any:
        """Coerce, clamp, and step-snap a raw value into this parameter's valid domain."""
        if self.type == "bool":
            return self._coerce_bool(raw)
        if self.type == "enum":
            return self._coerce_enum(raw)
        if self.type == "int":
            return self._coerce_int(raw)
        return self._coerce_float(raw)

    def _coerce_bool(self, raw: Any) -> bool:
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return bool(raw)
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in {"true", "1", "yes", "on"}:
                return True
            if low in {"false", "0", "no", "off"}:
                return False
        return bool(self.default)

    def _coerce_enum(self, raw: Any) -> Any:
        if raw in self.choices:
            return raw
        if self.default in self.choices:
            return self.default
        return self.choices[0]

    def _clamp_numeric(self, val: float) -> float:
        if self.min_value is not None:
            val = max(float(self.min_value), val)
        if self.max_value is not None:
            val = min(float(self.max_value), val)
        return val

    def _snap_numeric(self, val: float) -> float:
        if self.step is None:
            return val
        anchor = float(self.min_value) if self.min_value is not None else 0.0
        steps = round((val - anchor) / self.step)
        snapped = anchor + steps * self.step
        if self.max_value is not None and snapped > float(self.max_value) + 1e-9:
            max_steps = math.floor((float(self.max_value) - anchor) / self.step + 1e-9)
            snapped = anchor + max_steps * self.step
        if self.min_value is not None and snapped < float(self.min_value) - 1e-9:
            min_steps = math.ceil((float(self.min_value) - anchor) / self.step - 1e-9)
            snapped = anchor + min_steps * self.step
        return self._clamp_numeric(snapped)

    def _coerce_int(self, raw: Any) -> int:
        val: float
        if isinstance(raw, bool):
            val = float(self.default)
        else:
            try:
                val = float(raw)
                if math.isnan(val) or math.isinf(val):
                    val = float(self.default)
            except (TypeError, ValueError):
                val = float(self.default)
        val = self._clamp_numeric(val)
        val = self._snap_numeric(val)
        return int(round(val))

    def _coerce_float(self, raw: Any) -> float:
        val: float
        if isinstance(raw, bool):
            val = float(self.default)
        else:
            try:
                val = float(raw)
                if math.isnan(val) or math.isinf(val):
                    val = float(self.default)
            except (TypeError, ValueError):
                val = float(self.default)
        val = self._clamp_numeric(val)
        val = self._snap_numeric(val)
        return _clean_float(val)

    def effective_step(self) -> float:
        """Return a deterministic perturbation step size for numeric parameters."""
        if self.step is not None:
            return float(self.step)
        if self.type == "int":
            return 1.0
        if self.min_value is not None and self.max_value is not None:
            span = float(self.max_value) - float(self.min_value)
            if span > 0:
                return _clean_float(max(0.01, span * 0.15))
        return 0.05


class ParamSpace(BaseModel):
    """Dynamic schema of target parameters, hot-applicability flags, and sum constraints."""

    params: list[ParamSpec] = Field(default_factory=list)
    sum_constraints: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_space(self) -> ParamSpace:
        seen: set[str] = set()
        by_name: dict[str, ParamSpec] = {}
        for spec in self.params:
            if spec.name in seen:
                raise ValueError(f"Duplicate parameter name in ParamSpace: '{spec.name}'")
            seen.add(spec.name)
            by_name[spec.name] = spec

        for group in self.sum_constraints:
            if len(group) < 2:
                raise ValueError(
                    f"sum_constraints group must contain >=2 parameters, got {group}"
                )
            for name in group:
                if name not in by_name:
                    raise ValueError(
                        f"sum_constraints references unknown parameter '{name}'"
                    )
                if by_name[name].type != "float":
                    raise ValueError(
                        f"sum_constraints parameter '{name}' must have type 'float', "
                        f"got '{by_name[name].type}'"
                    )
        return self

    def _spec_map(self) -> dict[str, ParamSpec]:
        return {p.name: p for p in self.params}

    def hot_param_names(self) -> set[str]:
        """Return names of parameters safe to hot-apply at query time."""
        return {p.name for p in self.params if p.hot_applicable}

    def non_hot_specs(self) -> list[ParamSpec]:
        """Return parameter specs that require offline re-indexing or code deployment."""
        return [p for p in self.params if not p.hot_applicable]

    def domain_param_names(self, domain: Literal["retrieval", "grounding"]) -> set[str]:
        """Return hot-applicable parameter names owned by a specific specialist domain."""
        return {p.name for p in self.params if p.hot_applicable and p.domain == domain}

    def default_config(self, *, hot_only: bool = True) -> dict[str, Any]:
        """Return the sanitized default config dict for this parameter space."""
        selected = [p for p in self.params if (p.hot_applicable or not hot_only)]
        raw_defaults = {p.name: p.default for p in selected}
        return self._sanitize_selected(raw_defaults, selected)

    def sanitize_config(
        self,
        raw: dict[str, Any],
        *,
        hot_only: bool = True,
    ) -> dict[str, Any]:
        """Merge raw overrides onto defaults, coerce/clamp/snap values, and enforce sum=1.0."""
        selected = [p for p in self.params if (p.hot_applicable or not hot_only)]
        merged = {p.name: p.default for p in selected}
        if isinstance(raw, dict):
            allowed = {p.name for p in selected}
            for k, v in raw.items():
                if k in allowed and v is not None:
                    merged[k] = v
        return self._sanitize_selected(merged, selected)

    def _sanitize_selected(
        self,
        values: dict[str, Any],
        selected: list[ParamSpec],
    ) -> dict[str, Any]:
        spec_by_name = {p.name: p for p in selected}
        result: dict[str, Any] = {p.name: p.coerce_value(values[p.name]) for p in selected}

        for group in self.sum_constraints:
            if not all(name in result for name in group):
                continue
            raw_vals = [max(0.0, float(result[name])) for name in group]
            total = sum(raw_vals)
            if total <= 0.0:
                normalized = [1.0 / len(group)] * len(group)
            else:
                normalized = [v / total for v in raw_vals]

            running = 0.0
            for idx, name in enumerate(group):
                spec = spec_by_name[name]
                if idx < len(group) - 1:
                    val = normalized[idx]
                    val = spec._clamp_numeric(val)
                    val = _clean_float(val)
                    result[name] = val
                    running += val
                else:
                    remainder = _clean_float(1.0 - running)
                    clamped = spec._clamp_numeric(remainder)
                    if abs(clamped - remainder) > 1e-6:
                        # Adjust preceding element to preserve exact sum == 1.0 within bounds.
                        delta = remainder - clamped
                        prev_name = group[idx - 1]
                        prev_spec = spec_by_name[prev_name]
                        adjusted_prev = _clean_float(
                            prev_spec._clamp_numeric(float(result[prev_name]) + delta)
                        )
                        result[prev_name] = adjusted_prev
                        running = sum(float(result[n]) for n in group[:-1])
                        remainder = _clean_float(1.0 - running)
                    result[name] = _clean_float(remainder)

        return result

    def fingerprint(self, config: dict[str, Any]) -> str:
        """Return a deterministic 16-char SHA-256 fingerprint for a config dictionary."""
        payload = json.dumps(config, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _sample_random_config(
        self, rng: random.Random, hot_specs: list[ParamSpec]
    ) -> dict[str, Any]:
        raw: dict[str, Any] = {}
        for spec in hot_specs:
            if spec.type == "bool":
                raw[spec.name] = rng.choice([True, False])
            elif spec.type == "enum":
                raw[spec.name] = rng.choice(spec.choices)
            elif spec.type == "int":
                lo = int(spec.min_value) if spec.min_value is not None else int(spec.default) - 3
                hi = int(spec.max_value) if spec.max_value is not None else int(spec.default) + 3
                step = max(1, int(round(spec.step))) if spec.step is not None else 1
                grid = list(range(lo, hi + 1, step)) or [int(spec.default)]
                raw[spec.name] = rng.choice(grid)
            else:
                lo = float(spec.min_value) if spec.min_value is not None else 0.0
                hi = float(spec.max_value) if spec.max_value is not None else 1.0
                if spec.step is not None:
                    count = max(1, int(math.floor((hi - lo) / spec.step + 1e-9)))
                    raw[spec.name] = lo + rng.randint(0, count) * spec.step
                else:
                    raw[spec.name] = rng.uniform(lo, hi)
        return self.sanitize_config(raw, hot_only=True)

    def propose_candidates(
        self,
        current_best: dict[str, Any],
        *,
        round_num: int,
        tested_fingerprints: set[str],
        proposed_hints: dict[str, Any] | None = None,
        max_candidates: int = 3,
        seed: int = 42,
    ) -> tuple[list[dict[str, Any]], int]:
        """Generate up to max_candidates deduplicated deterministic hot-apply candidates."""
        base = self.sanitize_config(current_best, hot_only=True)
        hot_specs = [p for p in self.params if p.hot_applicable]
        if not hot_specs or max_candidates <= 0:
            return [], 0

        seen = set(tested_fingerprints)
        candidates: list[dict[str, Any]] = []
        deduplicated = 0

        def _try_add(
            label: str,
            raw_cfg: dict[str, Any],
            rationale: str,
            tradeoff: str,
        ) -> bool:
            nonlocal deduplicated
            sanitized = self.sanitize_config(raw_cfg, hot_only=True)
            fp = self.fingerprint(sanitized)
            if fp in seen:
                deduplicated += 1
                return False
            seen.add(fp)
            candidates.append(
                {
                    "label": label,
                    "strategy": "hot_apply",
                    "track": "hot_apply",
                    "config": sanitized,
                    "rationale": rationale,
                    "expected_tradeoff": tradeoff,
                }
            )
            return True

        # 1. Hint-guided candidate applying sanitized specialist hints onto current_best.
        if proposed_hints:
            hot_names = self.hot_param_names()
            filtered_hints = {k: v for k, v in proposed_hints.items() if k in hot_names}
            if filtered_hints:
                hinted = {**base, **filtered_hints}
                changed_keys = sorted(filtered_hints.keys())
                _try_add(
                    f"R{round_num}-Hint: Specialist-Guided Hot Config",
                    hinted,
                    f"Applies specialist hints on {', '.join(changed_keys)}.",
                    "Targets highest-signal domain failures with bounded hot parameters.",
                )

        if len(candidates) >= max_candidates:
            return candidates, deduplicated

        # 2. Deterministic coordinate / directional perturbations around current_best.
        sum_member_names = {name for group in self.sum_constraints for name in group}
        perturb_pool: list[tuple[str, dict[str, Any], str, str]] = []

        # Rotate spec order across rounds for balanced coverage.
        offset = (max(1, round_num) - 1) % len(hot_specs)
        rotated_specs = hot_specs[offset:] + hot_specs[:offset]

        # Prioritize bool toggles and enum alternatives first, then numeric steps.
        for spec in rotated_specs:
            cur = base[spec.name]
            if spec.type == "bool":
                toggled = not bool(cur)
                perturb_pool.append(
                    (
                        f"R{round_num}-Toggle: {spec.name}={toggled}",
                        {**base, spec.name: toggled},
                        f"Toggles boolean parameter '{spec.name}' from {cur} to {toggled}.",
                        f"Evaluates direct impact of enabling/disabling {spec.name}.",
                    )
                )
            elif spec.type == "enum":
                for alt in spec.choices:
                    if alt != cur:
                        perturb_pool.append(
                            (
                                f"R{round_num}-Enum: {spec.name}={alt}",
                                {**base, spec.name: alt},
                                f"Switches enum '{spec.name}' from {cur} to {alt}.",
                                f"Probes alternate strategy '{alt}' for {spec.name}.",
                            )
                        )

        # Sum-constrained group shifts.
        spec_by_name = self._spec_map()
        for group in self.sum_constraints:
            if not all(name in base for name in group):
                continue
            step = spec_by_name[group[0]].effective_step()
            for direction, sign_label in ((1.0, "up"), (-1.0, "down")):
                shifted = dict(base)
                shifted[group[0]] = float(base[group[0]]) + direction * step
                shifted[group[-1]] = max(0.0, float(base[group[-1]]) - direction * step)
                perturb_pool.append(
                    (
                        f"R{round_num}-Balance: {group[0]} {sign_label}",
                        shifted,
                        f"Rebalances constrained group {group} by {direction * step:+.4f}.",
                        "Explores weighting tradeoff while preserving sum == 1.0.",
                    )
                )

        # Numeric up/down coordinate perturbations.
        for spec in rotated_specs:
            if spec.type not in {"int", "float"} or spec.name in sum_member_names:
                continue
            cur_num = float(base[spec.name])
            step = spec.effective_step()
            for mult in (1, -1, 2, -2):
                cand_val = cur_num + mult * step
                cand_cfg = {**base, spec.name: cand_val}
                sanitized_val = self.sanitize_config(cand_cfg, hot_only=True)[spec.name]
                if sanitized_val == base[spec.name]:
                    continue
                direction = "up" if mult > 0 else "down"
                perturb_pool.append(
                    (
                        f"R{round_num}-Step: {spec.name}={sanitized_val}",
                        cand_cfg,
                        (
                            f"Steps '{spec.name}' {direction} from "
                            f"{base[spec.name]} to {sanitized_val}."
                        ),
                        f"Probes local sensitivity along {spec.name}.",
                    )
                )

        for label, cfg, rationale, tradeoff in perturb_pool:
            if len(candidates) >= max_candidates:
                break
            _try_add(label, cfg, rationale, tradeoff)

        # 3. Deterministic seeded space-filling exploration probes.
        rng = random.Random(seed + round_num * 9973)
        probe_idx = 0
        for _ in range(32):
            if len(candidates) >= max_candidates:
                break
            probe_cfg = self._sample_random_config(rng, hot_specs)
            probe_idx += 1
            _try_add(
                f"R{round_num}-Explore-{probe_idx}: Space-Filling Probe",
                probe_cfg,
                f"Deterministic seeded exploration probe #{probe_idx} across hot params.",
                "Escapes local optima across multi-parameter combinations.",
            )

        return candidates, deduplicated
