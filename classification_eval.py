"""
Shared test-set evaluation: confusion matrix, per-class recall/precision, ROC.

Use with numpy labels y_true and model probability scores y_score (softmax or
sigmoid positive-class scores for binary).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def _as_int_labels(y):
    return np.asarray(y).astype(int).ravel()


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(num, dtype=float)
    return np.divide(num, den, out=out, where=den != 0)


def _show_or_save(fig, save_dir, filename):
    """Save the figure when save_dir is given, otherwise show it on screen."""
    fig.tight_layout()
    if save_dir is None:
        plt.show()
    else:
        fig.savefig(Path(save_dir) / filename, dpi=120)
    plt.close(fig)


def multiclass_eval(
    y_true,
    y_score,
    class_labels: list[str],
    *,
    cm_title: str = "Confusion matrix (true → predicted)",
    roc_title: str = "ROC (one-vs-rest)",
    save_dir=None,
):
    """
    y_true: (N,) int class indices; y_score: (N, C) softmax probabilities.
    Returns the metrics as a dict. Balanced accuracy is the mean recall over classes.
    """
    y_true = _as_int_labels(y_true)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = np.argmax(y_score, axis=1)
    n = len(class_labels)
    codes = np.arange(n)
    cm = confusion_matrix(y_true, y_pred, labels=codes)
    display_labels = [f"{i}: {name}" for i, name in enumerate(class_labels)]

    fig, ax = plt.subplots(figsize=(max(6.0, n * 0.85), max(5.0, n * 0.8)))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels).plot(
        ax=ax, xticks_rotation=45, colorbar=False
    )
    ax.set_title(cm_title)
    _show_or_save(fig, save_dir, "confusion_matrix.png")

    row_sum = cm.sum(axis=1).astype(float)
    col_sum = cm.sum(axis=0).astype(float)
    recall = _safe_div(np.diag(cm).astype(float), row_sum)
    precision = _safe_div(np.diag(cm).astype(float), col_sum)
    print("Per-class recall & precision (from confusion matrix):")
    for i, name in enumerate(class_labels):
        print(
            f"  code {i} ({name}): recall={recall[i]:.4f}, precision={precision[i]:.4f}"
        )

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Balanced accuracy (macro recall): {balanced_accuracy:.4f}")
    print(f"Macro precision: {macro_precision:.4f}")

    try:
        macro_auc = roc_auc_score(
            y_true, y_score, multi_class="ovr", average="macro", labels=codes
        )
        print(f"\nMacro-averaged ROC AUC (OvR): {macro_auc:.4f}")
    except ValueError as e:
        macro_auc = None
        print(f"\nMacro ROC AUC: n/a ({e})")

    pairs = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], i, j))
    pairs.sort(reverse=True)
    print("\nMost confused pairs (true → predicted, off-diagonal counts):")
    for count, i, j in pairs[:10]:
        print(
            f"  {count:4d}  true {i} ({class_labels[i]}) → pred {j} ({class_labels[j]})"
        )

    _plot_multiclass_roc_ovr(y_true, y_score, class_labels, roc_title, save_dir)
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_auc": macro_auc,
        "recall_per_class": dict(zip(class_labels, recall.tolist())),
        "precision_per_class": dict(zip(class_labels, precision.tolist())),
        "confusion_matrix": cm.tolist(),
    }


def _plot_multiclass_roc_ovr(y_true, y_score, class_labels, title, save_dir=None):
    y_true = _as_int_labels(y_true)
    y_score = np.asarray(y_score, dtype=float)
    n_classes = y_score.shape[1]
    classes = np.arange(n_classes)
    y_bin = label_binarize(y_true, classes=classes)

    fig, ax = plt.subplots(figsize=(9, 7))
    for i in range(n_classes):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        if len(np.unique(fpr)) < 2:
            continue
        roc_auc = auc(fpr, tpr)
        label = f"{i}: {class_labels[i]} (AUC={roc_auc:.3f})"
        ax.plot(fpr, tpr, lw=1.2, label=label)

    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(fontsize=7 if n_classes > 12 else 9, loc="lower right")
    ax.grid(alpha=0.3)
    _show_or_save(fig, save_dir, "roc_curves.png")


def binary_eval(
    y_true,
    y_score,
    *,
    class_labels: tuple[str, str] | list[str],
    threshold: float = 0.5,
    cm_title: str = "Confusion matrix (binary)",
    roc_title: str = "ROC curve",
):
    """y_true: (N,) 0/1; y_score: (N,) P(class 1)."""
    y_true = _as_int_labels(y_true)
    y_score = np.asarray(y_score, dtype=float).ravel()
    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=list(class_labels)
    ).plot(ax=ax)
    ax.set_title(f"{cm_title} (threshold={threshold})")
    plt.tight_layout()
    plt.show()

    row_sum = cm.sum(axis=1).astype(float)
    col_sum = cm.sum(axis=0).astype(float)
    recall = _safe_div(np.diag(cm).astype(float), row_sum)
    precision = _safe_div(np.diag(cm).astype(float), col_sum)
    print("Per-class recall & precision:")
    for i, name in enumerate(class_labels):
        print(
            f"  code {i} ({name}): recall={recall[i]:.4f}, precision={precision[i]:.4f}"
        )

    try:
        bin_auc = roc_auc_score(y_true, y_score)
        print(f"\nROC AUC: {bin_auc:.4f}")
    except ValueError as e:
        print(f"\nROC AUC: n/a ({e})")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(roc_title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    return cm


def collect_labels_from_tf_dataset(dataset):
    """Stack integer labels from a tf.data.Dataset yielding (x, y)."""
    parts = []
    for _, labels in dataset:
        parts.append(labels.numpy())
    return np.concatenate(parts, axis=0)


def predict_tf_dataset(model, dataset):
    """Run model.predict on a tf.data.Dataset; returns (N, C) or (N, 1)."""
    return np.asarray(model.predict(dataset, verbose=0), dtype=float)
