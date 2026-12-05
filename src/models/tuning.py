from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.models.registry import ModelSpec
from src.models.wrapper import FraudModel, log_odds
from src.preprocessing.pipeline import build_preprocessor
from src.preprocessing.sampling import STRATEGIES, apply_strategy


def fit_candidate(spec: ModelSpec, params: dict, strategy: str, features, target, config: dict) -> FraudModel:
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)
    sampling = config["sampling"]
    resampled, labels, weights = apply_strategy(
        transformed, target, strategy, sampling["smote_ratio"], sampling["smote_neighbors"], config["seed"]
    )
    estimator = spec.factory(**params)
    if weights is None:
        estimator.fit(resampled, labels)
    else:
        estimator.fit(resampled, labels, sample_weight=weights)
    return FraudModel(preprocessor, estimator)


def candidate_list(spec: ModelSpec, maximum: int, seed: int) -> list[tuple[dict, str]]:
    names = list(spec.grid)
    combinations = [dict(zip(names, values)) for values in product(*spec.grid.values())]
    candidates = [(params, strategy) for params in combinations for strategy in STRATEGIES]
    if len(candidates) <= maximum:
        return candidates
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(candidates), maximum, replace=False)
    return [candidates[index] for index in sorted(chosen)]


def cross_validate(spec, params, strategy, features, target, config) -> tuple[list[float], np.ndarray]:
    folds = StratifiedKFold(n_splits=config["tuning"]["folds"], shuffle=True, random_state=config["seed"])
    scores = []
    out_of_fold = np.zeros(len(target))
    for train_index, holdout_index in folds.split(features, target):
        model = fit_candidate(
            spec, params, strategy, features.iloc[train_index], target.iloc[train_index], config
        )
        predicted = model.raw_scores(features.iloc[holdout_index])
        out_of_fold[holdout_index] = predicted
        scores.append(float(average_precision_score(target.iloc[holdout_index], predicted)))
    return scores, out_of_fold


def tuning_subset(features, target, maximum: int, seed: int):
    if len(target) <= maximum:
        return features, target
    fraud_index = target.index[target == 1]
    legitimate_index = target.index[target == 0]
    keep = max(maximum - len(fraud_index), len(fraud_index))
    if keep < len(legitimate_index):
        legitimate_index, _ = train_test_split(legitimate_index, train_size=keep, random_state=seed)
    selected = fraud_index.append(legitimate_index)
    return features.loc[selected], target.loc[selected]


def tune_and_fit(spec: ModelSpec, features, target, config: dict) -> tuple[FraudModel, dict]:
    search_features, search_target = tuning_subset(
        features, target, config["tuning"]["max_rows"], config["seed"]
    )
    trials = []
    for params, strategy in candidate_list(spec, config["tuning"]["max_candidates"], config["seed"]):
        scores, _ = cross_validate(spec, params, strategy, search_features, search_target, config)
        trials.append(
            {"params": params, "strategy": strategy, "cv_pr_auc": float(np.mean(scores)), "cv_std": float(np.std(scores))}
        )
    best = max(trials, key=lambda trial: trial["cv_pr_auc"])
    scores, out_of_fold = cross_validate(
        spec, best["params"], best["strategy"], features, target, config
    )
    calibrator = LogisticRegression(C=1e6, max_iter=1000).fit(log_odds(out_of_fold), target)
    model = fit_candidate(spec, best["params"], best["strategy"], features, target, config)
    model.calibrator = calibrator
    details = {
        "params": best["params"],
        "strategy": best["strategy"],
        "cv_pr_auc": float(np.mean(scores)),
        "cv_std": float(np.std(scores)),
        "trials": trials,
    }
    return model, details
