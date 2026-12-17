"""Plotting utilities for EDA, model comparison, ROC/PR curves, and confusion matrices."""

from pathlib import Path
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, auc, precision_recall_curve, roc_curve

sns.set_theme(style="whitegrid", palette="deep")


def plot_eda_cancellation_overview(df: pd.DataFrame, out_path: Path) -> None:
    """Plot overall cancellation distribution and cancellation rate by hotel & deposit type."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    counts = df["is_canceled"].value_counts().sort_index()
    labels = ["Not Canceled (0)", "Canceled (1)"]
    colors = ["#2b7bba", "#e06c4d"]
    bars = axes[0].bar(labels, counts.values, color=colors, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + len(df) * 0.015,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_title("Target Distribution (Deduplicated)")
    axes[0].set_ylabel("Bookings")
    axes[0].set_ylim(0, max(counts.values) * 1.18)

    hotel_rate = df.groupby("hotel")["is_canceled"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=hotel_rate.index, y=hotel_rate.values, hue=hotel_rate.index, legend=False, ax=axes[1], palette="Blues_d")
    for idx, val in enumerate(hotel_rate.values):
        axes[1].text(idx, val + 1.0, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[1].set_title("Cancellation Rate by Hotel Type")
    axes[1].set_ylabel("Cancellation Rate (%)")
    axes[1].set_ylim(0, max(hotel_rate.values) * 1.2)

    dep_rate = df.groupby("deposit_type")["is_canceled"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=dep_rate.index, y=dep_rate.values, hue=dep_rate.index, legend=False, ax=axes[2], palette="Oranges_d")
    for idx, val in enumerate(dep_rate.values):
        axes[2].text(idx, val + 1.5, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[2].set_title("Cancellation Rate by Deposit Type")
    axes[2].set_ylabel("Cancellation Rate (%)")
    axes[2].set_ylim(0, 112)

    fig.suptitle("Hotel Booking Demand — Exploratory Cancellation Overview", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: list[str], out_path: Path) -> None:
    """Plot correlation heatmap of numeric features with target is_canceled."""
    cols = ["is_canceled"] + [c for c in numeric_cols if c in df.columns]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Numeric Feature Correlation Matrix (Clean Features)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_pr_curves(
    y_true: np.ndarray,
    prob_map: dict[str, np.ndarray],
    out_path: Path,
    title_prefix: str = "Model Comparison",
) -> None:
    """Plot side-by-side ROC and Precision-Recall curves for evaluated models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for name, y_prob in prob_map.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.4f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC = {pr_auc:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
    axes[0].set_title(f"{title_prefix} — ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=9)

    baseline_rate = float(np.mean(y_true))
    axes[1].axhline(baseline_rate, color="k", linestyle="--", linewidth=1, label=f"No-Skill ({baseline_rate:.3f})")
    axes[1].set_title(f"{title_prefix} — Precision-Recall Curves")
    axes[1].set_xlabel("Recall (Canceled)")
    axes[1].set_ylabel("Precision (Canceled)")
    axes[1].legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    out_path: Path,
) -> None:
    """Plot raw and normalized confusion matrices side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    labels = ["Not Canceled (0)", "Canceled (1)"]

    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=labels, cmap="Blues", values_format=",d", ax=axes[0], colorbar=False
    )
    axes[0].set_title(f"{model_name} — Counts")

    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=labels, cmap="Blues", normalize="true", values_format=".2%", ax=axes[1], colorbar=False
    )
    axes[1].set_title(f"{model_name} — Row-Normalized")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison_bar(results_df: pd.DataFrame, out_path: Path, title: str) -> None:
    """Plot grouped bar chart comparing Accuracy, F1 (macro), F1 (Canceled), and ROC-AUC."""
    metrics = ["accuracy", "f1_macro", "f1_canceled", "roc_auc"]
    pretty = ["Accuracy", "F1 (Macro)", "F1 (Canceled=1)", "ROC-AUC"]
    melted = results_df.melt(id_vars=["model"], value_vars=metrics, var_name="metric", value_name="score")
    melted["metric"] = melted["metric"].map(dict(zip(metrics, pretty)))

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax, palette="viridis")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(loc="lower right", ncol=2)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

