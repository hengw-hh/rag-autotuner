"""Deterministic paired bootstrap significance testing and Dev/Holdout generalization checks."""

from __future__ import annotations

import random
from typing import Literal

from src.schemas.report import GeneralizationCheck, PairedSignificanceReport


def compute_paired_significance(
    baseline_scores: list[float],
    candidate_scores: list[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> PairedSignificanceReport:
    """Compute paired bootstrap 95% CI, win/loss/tie counts, and two-sided sign-flip p-value."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError(
            f"baseline_scores ({len(baseline_scores)}) and candidate_scores "
            f"({len(candidate_scores)}) must have equal length."
        )

    n = len(baseline_scores)
    if n == 0:
        return PairedSignificanceReport(
            sample_count=0,
            mean_delta=0.0,
            ci_low=0.0,
            ci_high=0.0,
            p_value=1.0,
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

    verdict: Literal["significant_gain", "inconclusive", "regression"]
    if mean_r > 0 and ci_low_r > 0:
        verdict = "significant_gain"
    elif mean_r < 0 and ci_high_r < 0:
        verdict = "regression"
    else:
        verdict = "inconclusive"

    significant = verdict == "significant_gain"
    summary = (
        f"Paired delta {mean_r:+.4f} (95% CI [{ci_low_r:+.4f}, {ci_high_r:+.4f}], "
        f"p={p_val_r:.4f}, W/L/T={wins}/{losses}/{ties}, n={n}) -> {verdict}."
    )
    return PairedSignificanceReport(
        sample_count=n,
        mean_delta=mean_r,
        ci_low=ci_low_r,
        ci_high=ci_high_r,
        p_value=p_val_r,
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
