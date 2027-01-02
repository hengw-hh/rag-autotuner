"""Deterministic paired bootstrap significance testing and Dev/Holdout generalization checks."""

from __future__ import annotations

import random
from typing import Literal

from src.schemas.report import GeneralizationCheck, PairedSignificanceReport


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiple-testing correction to a list of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, raw_p) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, max(0.0, raw_p) * factor)
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(min(1.0, running_max), 4)
    return adjusted


def compute_paired_significance(
    baseline_scores: list[float],
    candidate_scores: list[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    num_candidates: int = 1,
    alpha: float = 0.05,
) -> PairedSignificanceReport:
    """Compute paired bootstrap 95% CI, win/loss/tie counts, and Holm-Bonferroni p-value."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError(
            f"baseline_scores ({len(baseline_scores)}) and candidate_scores "
            f"({len(candidate_scores)}) must have equal length."
        )

    m = max(1, int(num_candidates))
    n = len(baseline_scores)
    if n == 0:
        return PairedSignificanceReport(
            sample_count=0,
            mean_delta=0.0,
            ci_low=0.0,
            ci_high=0.0,
            p_value=1.0,
            adjusted_p_value=1.0,
            num_candidates=m,
            wins=0,
            losses=0,
            ties=0,
            significant=False,
            verdict="inconclusive",
            summary="No paired samples available for significance testing.",
        )

    deltas = [
        float(cand) - float(base)
        for base, cand in zip(baseline_scores, candidate_scores, strict=True)
    ]
    wins = sum(1 for d in deltas if d > 1e-6)
    losses = sum(1 for d in deltas if d < -1e-6)
    ties = n - wins - losses
    mean_delta = sum(deltas) / n

    if n == 1:
        mean_r = round(mean_delta, 4)
        return PairedSignificanceReport(
            sample_count=1,
            mean_delta=mean_r,
            ci_low=mean_r,
            ci_high=mean_r,
            p_value=1.0,
            adjusted_p_value=1.0,
            num_candidates=m,
            wins=wins,
            losses=losses,
            ties=ties,
            significant=False,
            verdict="inconclusive",
            summary=(
                f"Single paired sample (delta={mean_r:+.4f}, W/L/T={wins}/{losses}/{ties}); "
                "insufficient sample size for statistical significance."
            ),
        )

    iters = max(1, int(n_bootstrap))
    rng = random.Random(seed)

    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()

    low_idx = int(0.025 * (iters - 1))
    high_idx = int(0.975 * (iters - 1))
    ci_low = boot_means[low_idx]
    ci_high = boot_means[high_idx]

    abs_obs = abs(mean_delta)
    if abs_obs <= 1e-12:
        p_value = 1.0
    else:
        extreme = 0
        for _ in range(iters):
            flipped_total = 0.0
            for d in deltas:
                flipped_total += d if rng.getrandbits(1) else -d
            if abs(flipped_total / n) >= abs_obs - 1e-12:
                extreme += 1
        p_value = (extreme + 1) / (iters + 1)

    mean_r = round(mean_delta, 4)
    ci_low_r = round(ci_low, 4)
    ci_high_r = round(ci_high, 4)
    p_val_r = round(max(0.0, min(1.0, p_value)), 4)
    # Holm-Bonferroni top-ranked adjustment across m evaluated candidates (mitigates Winner's Curse)
    adj_p_r = round(min(1.0, max(0.0, p_value) * m), 4)
    effective_p = adj_p_r if m > 1 else p_val_r

    verdict: Literal["significant_gain", "inconclusive", "regression"]
    if mean_r > 0 and ci_low_r > 0 and effective_p < alpha:
        verdict = "significant_gain"
    elif mean_r < 0 and ci_high_r < 0 and effective_p < alpha:
        verdict = "regression"
    else:
        verdict = "inconclusive"

    significant = verdict == "significant_gain"
    adj_clause = f", adj_p={adj_p_r:.4f} (m={m})" if m > 1 else ""
    summary = (
        f"Paired delta {mean_r:+.4f} (95% CI [{ci_low_r:+.4f}, {ci_high_r:+.4f}], "
        f"p={p_val_r:.4f}{adj_clause}, W/L/T={wins}/{losses}/{ties}, n={n}) -> {verdict}."
    )
    return PairedSignificanceReport(
        sample_count=n,
        mean_delta=mean_r,
        ci_low=ci_low_r,
        ci_high=ci_high_r,
        p_value=p_val_r,
        adjusted_p_value=adj_p_r,
        num_candidates=m,
        wins=wins,
        losses=losses,
        ties=ties,
        significant=significant,
        verdict=verdict,
        summary=summary,
    )


def evaluate_generalization(
    baseline_dev_score: float,
    best_dev_score: float,
    baseline_holdout_score: float,
    best_holdout_score: float,
) -> GeneralizationCheck:
    """Assess whether Dev improvement generalizes cleanly to the blind Holdout split."""
    dev_delta = round(float(best_dev_score) - float(baseline_dev_score), 4)
    holdout_delta = round(float(best_holdout_score) - float(baseline_holdout_score), 4)
    generalization_gap = round(dev_delta - holdout_delta, 4)

    overfit_warning = (holdout_delta <= -0.02) or (
        (dev_delta >= 0.02) and (holdout_delta <= 0.0 or generalization_gap >= 0.08)
    )

    status: Literal["healthy", "overfit_warning", "no_gain"]
    if overfit_warning:
        status = "overfit_warning"
        summary = (
            f"Overfit warning: Dev moved {dev_delta:+.4f} but blind Holdout moved "
            f"{holdout_delta:+.4f} (gap {generalization_gap:+.4f})."
        )
    elif dev_delta < 0.005:
        status = "no_gain"
        summary = (
            f"No material Dev gain ({dev_delta:+.4f}); Holdout delta is {holdout_delta:+.4f} "
            f"(gap {generalization_gap:+.4f})."
        )
    else:
        status = "healthy"
        summary = (
            f"Healthy generalization: Dev gained {dev_delta:+.4f} and blind Holdout gained "
            f"{holdout_delta:+.4f} (gap {generalization_gap:+.4f})."
        )

    return GeneralizationCheck(
        dev_delta=dev_delta,
        holdout_delta=holdout_delta,
        generalization_gap=generalization_gap,
        overfit_warning=overfit_warning,
        status=status,
        summary=summary,
    )
