"""Interval Lazy FCA with local candidate ranking and voting."""

from dataclasses import dataclass

import numpy as np


@dataclass
class CandidatePool:
    """Eligible training-anchor boxes and their same-class training coverage."""

    labels: np.ndarray
    supporters: np.ndarray
    relative: np.ndarray
    mean_width: np.ndarray
    max_width: np.ndarray
    class_sizes: np.ndarray


def coverage(
    train: np.ndarray, lower: np.ndarray, upper: np.ndarray, *, fast: bool = True
) -> np.ndarray:
    """Return a mask of the training rows covered by each candidate."""
    if not fast:
        return np.array([((train >= a) & (train <= b)).all(axis=1)
                         for a, b in zip(lower, upper, strict=True)])

    # Feature-wise range checks avoid an anchors × players × features array.
    covered = np.ones((len(lower), len(train)), dtype=bool)
    dense_dimensions = min(2, train.shape[1])
    for column in range(dense_dimensions):
        values = train[:, column]
        covered &= (values >= lower[:, column, None]) & (values <= upper[:, column, None])
    if dense_dimensions == train.shape[1]:
        return covered

    anchors, players = np.nonzero(covered)
    for column in range(dense_dimensions, train.shape[1]):
        values = train[players, column]
        keep = (values >= lower[anchors, column]) & (values <= upper[anchors, column])
        covered[anchors[~keep], players[~keep]] = False
        anchors, players = anchors[keep], players[keep]
    return covered


def candidate_pool(
    train: np.ndarray, labels: np.ndarray, query: np.ndarray, ranges: np.ndarray,
    class_sizes: np.ndarray,
) -> CandidatePool:
    """Keep local boxes with at least two supporters and no opposite-class rows."""
    lower = np.minimum(train, query)
    upper = np.maximum(train, query)
    # A query is a corner of each box. The order of checks changes no cover.
    inside = coverage(train, lower, upper)
    counts = inside.sum(axis=1)
    same_class = labels[:, None] == labels[None, :]
    eligible = (counts >= 2) & (~(inside & ~same_class).any(axis=1))
    candidate_labels = labels[eligible]
    widths = (upper[eligible] - lower[eligible]) / ranges
    return CandidatePool(candidate_labels, inside[eligible], counts[eligible] / class_sizes[candidate_labels],
                         widths.mean(axis=1), widths.max(axis=1), class_sizes)


RANKINGS = ("Relative support", "Mean locality", "Max locality", "Support × locality",
            "Harmonic support/locality", "New supporters")


def select(
    pool: CandidatePool, k: int | None, *, metric: str = "Relative support",
    shared: bool = False, width_cap: float = np.inf, rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return selected box indices and the two class-relative vote totals.

    With per-class pools, k is a quota per class. For shared selection, k is
    the total quota. Static metrics rank boxes and keep relative-support votes.
    New-supporter selection counts each covered training player once.
    """
    eligible = np.flatnonzero(pool.max_width <= width_cap)
    relative = pool.relative
    locality = 1 / (1 + pool.mean_width)
    scores = {
        "Relative support": relative,
        "Mean locality": locality,
        "Max locality": 1 / (1 + pool.max_width),
        "Support × locality": relative * locality,
        "Harmonic support/locality": 2 * relative * locality / (relative + locality),
    }
    groups = (eligible,) if shared else tuple(eligible[pool.labels[eligible] == label] for label in (0, 1))
    retained: list[int] = []
    weights: list[float] = []
    for group in groups:
        if metric == "New supporters":
            remaining = pool.supporters[group].copy()
            for _ in range(len(group) if k is None else min(k, len(group))):
                gains = remaining.sum(axis=1) / pool.class_sizes[pool.labels[group]]
                best = int(gains.argmax())
                if gains[best] == 0:
                    break
                retained.append(int(group[best]))
                weights.append(float(gains[best]))
                remaining[:, remaining[best]] = False
        else:
            order = (rng.permutation(group) if rng is not None
                     else group[np.argsort(-scores[metric][group], kind="stable")])
            retained.extend(order[:k])
            weights.extend(relative[order[:k]])
    selected = np.array(retained, dtype=int)
    votes = np.bincount(pool.labels[selected], weights=np.asarray(weights, dtype=float), minlength=2)
    return selected, votes


def winner(votes: np.ndarray, class_sizes: np.ndarray) -> int:
    """Choose the larger score and use the training majority to break ties."""
    if abs(votes[0] - votes[1]) <= 1e-12:
        return int(class_sizes.argmax())
    return int(votes.argmax())
