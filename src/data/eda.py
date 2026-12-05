import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.loader import Dataset
from src.features.schema import INPUT_FEATURES, PCA_FEATURES, TARGET

CLASS_NAMES = {0: "Legitimate", 1: "Fraud"}


def summarise_dataset(frame: pd.DataFrame) -> dict:
    counts = frame[TARGET].value_counts()
    legitimate = int(counts.get(0, 0))
    fraud = int(counts.get(1, 0))
    quartile_low = frame[INPUT_FEATURES].quantile(0.25)
    quartile_high = frame[INPUT_FEATURES].quantile(0.75)
    spread = quartile_high - quartile_low
    outside = (frame[INPUT_FEATURES] < quartile_low - 1.5 * spread) | (
        frame[INPUT_FEATURES] > quartile_high + 1.5 * spread
    )
    correlations = frame[INPUT_FEATURES].corrwith(frame[TARGET]).sort_values(key=np.abs, ascending=False)
    amount_by_class = frame.groupby(TARGET)["Amount"].describe()
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "data_types": {name: str(kind) for name, kind in frame.dtypes.items()},
        "missing_values": {name: int(value) for name, value in frame.isna().sum().items()},
        "total_missing": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "legitimate": legitimate,
        "fraud": fraud,
        "fraud_percentage": float(100 * fraud / max(len(frame), 1)),
        "imbalance_ratio": float(legitimate / fraud) if fraud else None,
        "outlier_percentage": {name: float(100 * value) for name, value in outside.mean().items()},
        "class_correlation": {name: float(value) for name, value in correlations.items()},
        "amount_by_class": {
            CLASS_NAMES[index]: {key: float(value) for key, value in row.items()}
            for index, row in amount_by_class.iterrows()
        },
    }


def _save(figure, directory: Path, name: str) -> None:
    figure.tight_layout()
    figure.savefig(directory / name, dpi=130)
    plt.close(figure)


def create_eda_figures(frame: pd.DataFrame, directory: Path, label: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    named = frame.assign(Outcome=frame[TARGET].map(CLASS_NAMES))
    summary = summarise_dataset(frame)

    figure, axis = plt.subplots(figsize=(7, 4.5))
    counts = named["Outcome"].value_counts()
    bars = axis.bar(counts.index, counts.values, color=["#2f5d8a", "#c0504d"])
    axis.bar_label(bars, fmt="{:,.0f}")
    axis.set_yscale("log")
    axis.set_title(f"Class distribution (log scale) - {label}")
    _save(figure, directory, "class_distribution.png")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.histplot(np.log1p(frame["Amount"]), bins=60, ax=axes[0])
    axes[0].set_xlabel("log(1 + Amount)")
    axes[0].set_title("Amount distribution")
    sns.boxplot(data=named, x="Outcome", y="Amount", ax=axes[1])
    axes[1].set_yscale("symlog")
    axes[1].set_title("Amount by class")
    _save(figure, directory, "amount_distribution.png")

    figure, axis = plt.subplots(figsize=(11, 4.5))
    hours = frame["Time"] / 3600
    for outcome, color in ((0, "#2f5d8a"), (1, "#c0504d")):
        axis.hist(
            hours[frame[TARGET] == outcome], bins=48, density=True,
            histtype="step", linewidth=1.8, color=color, label=CLASS_NAMES[outcome],
        )
    axis.set_xlabel("Hours since first transaction")
    axis.set_ylabel("Density")
    axis.set_title("Transaction time by class")
    axis.legend()
    _save(figure, directory, "time_analysis.png")

    figure, axis = plt.subplots(figsize=(11, 9))
    sns.heatmap(frame[[*INPUT_FEATURES, TARGET]].corr(), cmap="coolwarm", center=0, ax=axis)
    axis.set_title("Correlation matrix")
    _save(figure, directory, "correlation_matrix.png")

    figure, axis = plt.subplots(figsize=(11, 4.5))
    outliers = pd.Series(summary["outlier_percentage"]).sort_values(ascending=False)
    axis.bar(outliers.index, outliers.values, color="#2f5d8a")
    axis.tick_params(axis="x", rotation=90)
    axis.set_ylabel("Rows outside 1.5 IQR (%)")
    axis.set_title("Outlier share by feature")
    _save(figure, directory, "outliers.png")

    strongest = [name for name in summary["class_correlation"] if name in PCA_FEATURES][:6]
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, name in zip(axes.ravel(), strongest):
        sns.kdeplot(data=named, x=name, hue="Outcome", common_norm=False, fill=True, ax=axis)
        axis.set_title(name)
    _save(figure, directory, "feature_distributions.png")

    figure, axis = plt.subplots(figsize=(11, 3.5))
    missing = pd.Series(summary["missing_values"])
    axis.bar(missing.index, missing.values, color="#2f5d8a")
    axis.set_ylim(0, max(1, missing.max()))
    axis.tick_params(axis="x", rotation=90)
    axis.set_title(f"Missing values by column (total {summary['total_missing']})")
    _save(figure, directory, "missing_values.png")


def run_eda(dataset: Dataset, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarise_dataset(dataset.frame)
    summary["data_source"] = dataset.source
    summary["data_description"] = dataset.description
    create_eda_figures(dataset.frame, directory / "eda", dataset.source)
    (directory / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    dataset.frame.describe().T.to_csv(directory / "eda_statistics.csv")
    ratio = summary["imbalance_ratio"]
    lines = [
        "# Exploratory Data Analysis",
        "",
        f"Data source: **{dataset.description}**",
        "",
        "| Measure | Value |",
        "| --- | --- |",
        f"| Rows | {summary['rows']:,} |",
        f"| Columns | {summary['columns']} |",
        f"| Missing values | {summary['total_missing']:,} |",
        f"| Duplicate rows | {summary['duplicate_rows']:,} |",
        f"| Legitimate | {summary['legitimate']:,} |",
        f"| Fraud | {summary['fraud']:,} |",
        f"| Fraud share | {summary['fraud_percentage']:.3f}% |",
        f"| Imbalance ratio | {ratio:.1f} : 1 |" if ratio else "| Imbalance ratio | n/a |",
        "",
        "## Amount by class",
        "",
        "| Class | Count | Mean | Median | Maximum |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, stats in summary["amount_by_class"].items():
        lines.append(
            f"| {name} | {stats['count']:,.0f} | {stats['mean']:.2f} | {stats['50%']:.2f} | {stats['max']:.2f} |"
        )
    lines += ["", "## Strongest linear correlation with Class", "", "| Feature | Correlation |", "| --- | --- |"]
    for name, value in list(summary["class_correlation"].items())[:10]:
        lines.append(f"| {name} | {value:.3f} |")
    lines += ["", "## Figures", ""]
    for figure in sorted((directory / "eda").glob("*.png")):
        lines.append(f"![{figure.stem}](eda/{figure.name})")
    (directory / "eda_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
