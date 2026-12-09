"""Comparison estimators for the same feature and split protocol as Lazy FCA."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def baselines(seed: int) -> dict:
    """Build fresh models for one split, with training-fitted scaling as needed."""
    return {
        "Decision tree": DecisionTreeClassifier(random_state=seed),
        "k-NN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(random_state=seed)),
        "Random forest": RandomForestClassifier(random_state=seed),
    }
