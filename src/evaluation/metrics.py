import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def threshold_metrics(target, scores, threshold: float) -> dict:
    target = np.asarray(target, dtype=int)
    predicted = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    return {
        "threshold": float(threshold),
        "accuracy": _ratio(tp + tn, len(target)),
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "false_positive_rate": _ratio(fp, fp + tn),
        "false_negative_rate": _ratio(fn, fn + tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def evaluate(target, scores, threshold: float, probabilistic: bool = True) -> dict:
    result = threshold_metrics(target, scores, threshold)
    two_classes = len(np.unique(target)) == 2
    result["roc_auc"] = float(roc_auc_score(target, scores)) if two_classes else None
    result["pr_auc"] = float(average_precision_score(target, scores)) if two_classes else None
    result["brier"] = float(brier_score_loss(target, scores)) if probabilistic else None
    return result


def bootstrap_interval(target, scores, seed: int, repeats: int = 500) -> list[float]:
    target, scores = np.asarray(target), np.asarray(scores)
    rng = np.random.default_rng(seed)
    positives, negatives = np.flatnonzero(target == 1), np.flatnonzero(target == 0)
    values = []
    for _ in range(repeats):
        index = np.concatenate(
            [rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
        )
        values.append(average_precision_score(target[index], scores[index]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def curve_points(target, scores, points: int = 200) -> dict:
    fpr, tpr, _ = roc_curve(target, scores)
    precision, recall, _ = precision_recall_curve(target, scores)

    def thin(first, second, detection_rate):
        steps = np.flatnonzero(np.diff(detection_rate))
        spaced = np.linspace(0, len(first) - 1, min(points, len(first))).astype(int)
        index = np.unique(np.concatenate([spaced, steps, steps + 1]))
        return [float(value) for value in first[index]], [float(value) for value in second[index]]

    roc_x, roc_y = thin(fpr, tpr, tpr)
    pr_x, pr_y = thin(recall, precision, recall)
    return {"fpr": roc_x, "tpr": roc_y, "recall": pr_x, "precision": pr_y}
