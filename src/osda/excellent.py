"""Reproduce the two-dataset Lazy FCA study and export report tables."""

from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from .baselines import baselines
from .data import Dataset, datasets
from .lazy_fca import RANKINGS, CandidatePool, candidate_pool, coverage, select, winner


SEEDS = (42, *range(9))
BUDGETS = (1, 3, 5, 10)
WIDTH_CAP = 0.30


def local_pools(dataset: Dataset, fit: np.ndarray, queries: np.ndarray) -> list[CandidatePool]:
    """Prepare fold-specific ranges and candidate lists."""
    train, labels = dataset.x[fit], dataset.y[fit]
    ranges = np.ptp(train, axis=0)
    ranges[ranges == 0] = 1
    sizes = np.bincount(labels, minlength=2)
    return [candidate_pool(train, labels, query, ranges, sizes) for query in dataset.x[queries]]


def decisions(pools: list[CandidatePool], k: int | None, **options) -> tuple[np.ndarray, ...]:
    """Collect predictions, margins, retained counts and mean selected widths."""
    rows = []
    for pool in pools:
        selected, votes = select(pool, k, **options)
        rows.append((winner(votes, pool.class_sizes), abs(votes[0] - votes[1]), len(selected),
                     pool.max_width[selected].mean() if len(selected) else np.nan))
    labels, margins, count, widths = np.array(rows).T
    return labels.astype(int), margins, count.astype(int), widths


def calibration(dataset: Dataset, fit: np.ndarray, seed: int) -> float:
    """Calibrate a vote-gap threshold on a validation split of the training data."""
    inner_fit, valid = train_test_split(fit, test_size=0.25, stratify=dataset.y[fit], random_state=seed)
    pred, margins, counts, _ = decisions(local_pools(dataset, inner_fit, valid), 3)
    thresholds = np.unique(np.r_[0, margins])
    feasible = []
    for threshold in thresholds:
        accepted = (counts > 0) & (margins > threshold + 1e-12)
        if accepted.mean() >= .75:
            feasible.append((accuracy_score(dataset.y[valid][accepted], pred[accepted]), accepted.mean(), threshold))
    return float(max(feasible)[2]) if feasible else 0.0


def runtime(dataset: Dataset, fit: np.ndarray, test: np.ndarray) -> dict:
    """Verify coverage equivalence and time three paired passes over 24 queries."""
    train = dataset.x[fit]
    bounds = [(np.minimum(train, q), np.maximum(train, q)) for q in dataset.x[test[:24]]]
    for lower, upper in bounds:
        np.testing.assert_array_equal(coverage(train, lower, upper), coverage(train, lower, upper, fast=False))
    elapsed = {False: [], True: []}
    for repeat in range(3):
        for fast in (False, True) if repeat % 2 == 0 else (True, False):
            start = perf_counter()
            for lower, upper in bounds:
                coverage(train, lower, upper, fast=fast)
            elapsed[fast].append((perf_counter() - start) * 1000 / len(bounds))
    before, after = np.median(elapsed[False]), np.median(elapsed[True])
    return {"dataset": dataset.name, "reference_ms_per_query": before, "optimized_ms_per_query": after,
            "speedup": before / after, "queries_verified": len(bounds)}


def run_study(csv_path: Path, output_dir: Path) -> dict[str, pd.DataFrame]:
    """Run each strategy and baseline on the same stratified test rows per split."""
    results, runtime_rows, abstention_rows = [], [], []
    for dataset in datasets(csv_path):
        print(f"Evaluating {dataset.name} ({dataset.x.shape[0]} rows, {dataset.x.shape[1]} features)", flush=True)
        for seed in SEEDS:
            fit, test = train_test_split(np.arange(len(dataset.y)), test_size=.30,
                                        stratify=dataset.y, random_state=seed)
            if seed == SEEDS[0]:
                runtime_rows.append(runtime(dataset, fit, test))
            pools = local_pools(dataset, fit, test)
            actual = dataset.y[test]
            median_eligible = np.median([len(pool.labels) for pool in pools])

            def record(method, k, predictions, votes=None, widths=None):
                results.append({
                    "dataset": dataset.name, "seed": seed, "method": method, "k": k,
                    "test_n": len(test), "accuracy": accuracy_score(actual, predictions),
                    "macro_f1": f1_score(actual, predictions, average="macro"),
                    "macro_precision": precision_score(actual, predictions, average="macro", zero_division=0),
                    "macro_recall": recall_score(actual, predictions, average="macro", zero_division=0),
                    "generated_per_query": len(fit) if votes is not None else np.nan,
                    "median_eligible": median_eligible if votes is not None else np.nan,
                    "median_votes": np.median(votes) if votes is not None else np.nan,
                    "fraction_with_votes": (votes > 0).mean() if votes is not None else np.nan,
                    "mean_box_width": np.nanmean(widths) if widths is not None and np.isfinite(widths).any() else np.nan,
                })

            for k in BUDGETS:
                for method, options in [
                    ("Relative support", {}),
                    ("Shared pool", {"shared": True}),
                    ("Random pruning", {"rng": np.random.default_rng(seed + k * 100)}),
                ]:
                    pred, _, counts, widths = decisions(pools, 2 * k if options.get("shared") else k, **options)
                    record(method, k, pred, counts, widths)
            for metric in RANKINGS[1:]:
                pred, _, counts, widths = decisions(pools, 3, metric=metric)
                record(metric, 3, pred, counts, widths)
            for method, k, options in [
                ("All eligible", None, {}),
                ("Width cap", 3, {"width_cap": WIDTH_CAP}),
            ]:
                pred, _, counts, widths = decisions(pools, k, **options)
                record(method, k or 0, pred, counts, widths)
            for name, model in baselines(seed).items():
                model.fit(dataset.x[fit], dataset.y[fit])
                record(name, 0, model.predict(dataset.x[test]))

            threshold = calibration(dataset, fit, seed)
            for mode, gap in [("Evidence only", 0), ("Calibrated margin", threshold)]:
                pred, margins, counts, _ = decisions(pools, 3)
                accepted = (counts > 0) & (margins > gap + 1e-12)
                abstention_rows.append({
                    "dataset": dataset.name, "seed": seed, "mode": mode, "threshold": gap,
                    "coverage": accepted.mean(), "accepted_n": int(accepted.sum()),
                    "accepted_accuracy": accuracy_score(actual[accepted], pred[accepted]) if accepted.any() else np.nan,
                })

    split_scores = pd.DataFrame(results)
    summary = split_scores.groupby(["dataset", "method", "k"], as_index=False).agg(
        mean_accuracy=("accuracy", "mean"), mean_macro_f1=("macro_f1", "mean"),
        sd_macro_f1=("macro_f1", "std"), mean_macro_precision=("macro_precision", "mean"),
        mean_macro_recall=("macro_recall", "mean"), generated_per_query=("generated_per_query", "first"),
        median_eligible=("median_eligible", "median"), median_votes=("median_votes", "median"),
        evidence_coverage=("fraction_with_votes", "mean"), mean_width=("mean_box_width", "mean"),
    )
    rank_rows, stability_rows = [], []
    for name, dataset_rows in split_scores.groupby("dataset"):
        scores = dataset_rows[(dataset_rows["k"] == 3) & dataset_rows["method"].isin(RANKINGS)]
        scores = scores.pivot(index="seed", columns="method", values="macro_f1")
        ranks = scores.rank(axis=1, ascending=False, method="average")
        for method in ranks:
            rank_rows.append({"dataset": name, "method": method, "mean_rank": ranks[method].mean(),
                              "sd_rank": ranks[method].std(), "best_rank": ranks[method].min(),
                              "worst_rank": ranks[method].max()})
        correlations = [float(np.corrcoef(a, b)[0, 1]) for a, b in combinations(ranks.to_numpy(), 2)
                        if np.ptp(a) > 0 and np.ptp(b) > 0]
        stability_rows.append({"dataset": name, "mean_spearman": np.mean(correlations) if correlations else np.nan,
                               "split_pairs": len(correlations)})

    tables = {"split_results": split_scores, "model_summary": summary, "rank_summary": pd.DataFrame(rank_rows),
              "rank_stability": pd.DataFrame(stability_rows), "coverage_runtime": pd.DataFrame(runtime_rows),
              "abstention": pd.DataFrame(abstention_rows)}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    return tables
