"""Load the immutable EPL source table and the public Wisconsin benchmark."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

EPL_CSV = Path("data/raw/epl_player_stats_24_25.csv")
EPL_FEATURES = ("Shots", "Tackles", "Progressive Carries", "Interceptions")


class Dataset(NamedTuple):
    name: str
    x: np.ndarray
    y: np.ndarray
    features: tuple[str, ...]
    labels: tuple[str, str]


def read_epl(path: Path) -> pd.DataFrame:
    """Read the source CSV without modifying or imputing its contents."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing EPL source file at {path}. See data/raw/README.md.")
    return pd.read_csv(path)


def datasets(csv_path: Path) -> list[Dataset]:
    """Return each input representation in the benchmark."""
    epl = read_epl(csv_path)
    epl = epl[epl["Position"].isin(["DEF", "FWD"]) & epl["Minutes"].ge(300)]
    counts = epl[list(EPL_FEATURES)].to_numpy(dtype=float)
    labels = epl["Position"].eq("FWD").to_numpy(dtype=int)
    rates = counts * (90 / epl["Minutes"].to_numpy()[:, None])
    wisconsin = load_breast_cancer()
    wisconsin_features = tuple(map(str, wisconsin.feature_names))
    wisconsin_labels = tuple(map(str, wisconsin.target_names))
    reduced_features = ("mean radius", "mean texture", "mean smoothness", "mean concavity")
    reduced = [wisconsin_features.index(name) for name in reduced_features]

    return [
        Dataset("EPL totals", counts, labels, EPL_FEATURES, ("DEF", "FWD")),
        Dataset("EPL per 90", rates, labels, EPL_FEATURES, ("DEF", "FWD")),
        Dataset("Wisconsin 30", wisconsin.data, wisconsin.target, wisconsin_features, wisconsin_labels),
        Dataset("Wisconsin 4", wisconsin.data[:, reduced], wisconsin.target, reduced_features, wisconsin_labels),
    ]
