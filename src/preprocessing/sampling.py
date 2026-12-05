import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import compute_sample_weight

STRATEGIES = ("none", "class_weight", "smote")


def smote(features, target, ratio: float = 0.1, neighbors: int = 5, seed: int = 42):
    features = np.asarray(features, dtype=float)
    target = np.asarray(target, dtype=int)
    minority = features[target == 1]
    majority_count = int((target == 0).sum())
    needed = int(ratio * majority_count) - len(minority)
    if needed <= 0 or len(minority) < 2:
        return features, target
    neighbors = min(neighbors, len(minority) - 1)
    search = NearestNeighbors(n_neighbors=neighbors + 1).fit(minority)
    adjacency = search.kneighbors(minority, return_distance=False)[:, 1:]
    rng = np.random.default_rng(seed)
    base = rng.integers(0, len(minority), needed)
    partner = adjacency[base, rng.integers(0, neighbors, needed)]
    gap = rng.random((needed, 1))
    synthetic = minority[base] + gap * (minority[partner] - minority[base])
    return (
        np.vstack([features, synthetic]),
        np.concatenate([target, np.ones(needed, dtype=int)]),
    )


def apply_strategy(
    features, target, strategy: str, ratio: float, neighbors: int, seed: int
):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown imbalance strategy: {strategy}")
    target = np.asarray(target, dtype=int)
    if strategy == "smote":
        features, target = smote(features, target, ratio, neighbors, seed)
        return features, target, None
    if strategy == "class_weight":
        return features, target, compute_sample_weight("balanced", target)
    return features, target, None
