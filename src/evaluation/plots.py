from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _save(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_curves(results: dict, directory: Path, prevalence: float, label: str) -> None:
    settings = (
        ("roc_curves.png", "fpr", "tpr", "roc_auc", "False positive rate", "True positive rate", "ROC curves"),
        ("precision_recall_curves.png", "recall", "precision", "pr_auc", "Recall", "Precision", "Precision-recall curves"),
    )
    for filename, x_key, y_key, score_key, x_label, y_label, title in settings:
        figure, axis = plt.subplots(figsize=(8.5, 6))
        for result in results.values():
            curve = result["curves"]
            axis.plot(curve[x_key], curve[y_key], label=f"{result['title']} ({result['test'][score_key]:.3f})")
        if x_key == "fpr":
            axis.plot([0, 1], [0, 1], "--", color="grey", label="Random")
        else:
            axis.axhline(prevalence, linestyle="--", color="grey", label=f"Prevalence {prevalence:.4f}")
        axis.set(xlabel=x_label, ylabel=y_label, title=f"{title} - test set ({label})")
        axis.legend(fontsize=8)
        _save(figure, directory / filename)


def plot_confusion_matrices(results: dict, directory: Path) -> None:
    columns = 3
    rows = int(np.ceil(len(results) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.6 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, result in zip(axes.ravel(), results.values()):
        test = result["test"]
        matrix = np.array(
            [
                [test["true_negatives"], test["false_positives"]],
                [test["false_negatives"], test["true_positives"]],
            ]
        )
        axis.axis("on")
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis,
            xticklabels=["Legitimate", "Fraud"], yticklabels=["Legitimate", "Fraud"],
        )
        axis.set(title=result["title"], xlabel="Predicted", ylabel="Actual")
    _save(figure, directory / "confusion_matrices.png")


def plot_comparison(results: dict, directory: Path) -> None:
    metrics = ["precision", "recall", "f1", "pr_auc", "balanced_accuracy"]
    titles = [result["title"] for result in results.values()]
    positions = np.arange(len(titles))
    figure, axis = plt.subplots(figsize=(12, 5.5))
    width = 0.16
    for offset, metric in enumerate(metrics):
        values = [result["test"][metric] for result in results.values()]
        axis.bar(positions + (offset - 2) * width, values, width, label=metric)
    axis.set_xticks(positions, titles, rotation=20, ha="right")
    axis.set_ylim(0, 1.15)
    axis.set_title("Test set comparison")
    axis.legend(ncol=5, fontsize=8)
    _save(figure, directory / "model_comparison.png")


def plot_importance(importance: dict, path: Path, title: str, x_label: str, top: int = 15) -> None:
    ordered = sorted(importance.items(), key=lambda item: item[1], reverse=True)[:top][::-1]
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh([name for name, _ in ordered], [value for _, value in ordered], color="#2f5d8a")
    axis.set(title=title, xlabel=x_label)
    _save(figure, path)


def plot_threshold_tradeoff(table, chosen: float, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(table["threshold"], table["precision"], label="Precision")
    axes[0].plot(table["threshold"], table["recall"], label="Recall")
    axes[0].set(title="Precision and recall by threshold", xlabel="Threshold")
    axes[1].plot(table["threshold"], table["false_negatives"], label="Missed fraud")
    axes[1].plot(table["threshold"], table["false_positives"], label="False alerts")
    axes[1].set_yscale("symlog")
    axes[1].set(title="Error counts by threshold (validation)", xlabel="Threshold")
    for axis in axes:
        axis.axvline(chosen, linestyle="--", color="grey", label=f"Chosen {chosen:.3f}")
        axis.legend()
    _save(figure, path)
