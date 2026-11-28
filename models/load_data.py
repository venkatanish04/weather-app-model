"""Generate and split small sample data for perceptron experiments."""

from typing import NamedTuple

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


class SampleData(NamedTuple):
    features_train: np.ndarray
    features_test: np.ndarray
    labels_train: np.ndarray
    labels_test: np.ndarray


def load_sample_data(
    n_samples: int = 120,
    test_size: float = 0.25,
    random_state: int = 42,
) -> SampleData:
    """Create reproducible two-feature sample data without reading image files."""
    features, labels = make_classification(
        n_samples=n_samples,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=1,
        class_sep=1.5,
        flip_y=0.03,
        random_state=random_state,
    )
    features_train, features_test, labels_train, labels_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    return SampleData(
        features_train=features_train,
        features_test=features_test,
        labels_train=labels_train,
        labels_test=labels_test,
    )
