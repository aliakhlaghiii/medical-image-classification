"""Training, final test and reporting shared by the feedforward net and the CNN."""

import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import balanced_accuracy_score
from tensorflow import keras

from classification_eval import (
    collect_labels_from_tf_dataset,
    multiclass_eval,
    predict_tf_dataset,
)


class ValBalancedAccuracy(keras.callbacks.Callback):
    """Add val_balanced_accuracy (mean recall over the classes) to the logs.

    Two thirds of the images are one class, so plain accuracy would reward a
    model that ignores the rare classes. Must come first in the callback list,
    because the callbacks after it read the value.
    """

    def __init__(self, val_ds):
        super().__init__()
        self.val_ds = val_ds
        self.y_true = collect_labels_from_tf_dataset(val_ds)

    def on_epoch_end(self, epoch, logs=None):
        y_pred = np.argmax(predict_tf_dataset(self.model, self.val_ds), axis=1)
        logs["val_balanced_accuracy"] = balanced_accuracy_score(self.y_true, y_pred)
        print(f" - val_balanced_accuracy: {logs['val_balanced_accuracy']:.4f}")


def train(model, train_ds, val_ds, *, epochs, class_weight, patience=8):
    """Train and keep the weights of the epoch with the best validation score."""
    callbacks = [
        ValBalancedAccuracy(val_ds),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_balanced_accuracy", mode="max", factor=0.5, patience=3, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_balanced_accuracy",
            mode="max",
            patience=patience,
            restore_best_weights=True,
        ),
    ]
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )


def plot_curves(history, out_dir):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["loss"]) + 1)
    left.plot(epochs, history["loss"], label="train (class-weighted)")
    left.plot(epochs, history["val_loss"], label="validation (unweighted)")
    left.set(title="Loss", xlabel="epoch", ylabel="loss")
    right.plot(epochs, history["val_accuracy"], label="validation accuracy")
    right.plot(epochs, history["val_balanced_accuracy"], label="validation balanced accuracy")
    right.set(title="Validation scores", xlabel="epoch", ylim=(0, 1))
    for ax in (left, right):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=120)
    plt.close(fig)


def report(model, history, test_ds, class_names, *, name, seed, results_dir="results"):
    """Score the model once on the test set and save figures and metrics."""
    out_dir = Path(results_dir) / name / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_curves(history.history, out_dir)

    y_true = collect_labels_from_tf_dataset(test_ds)
    y_score = predict_tf_dataset(model, test_ds)
    metrics = multiclass_eval(
        y_true,
        y_score,
        class_names,
        cm_title=f"Confusion matrix, {name}, test set",
        roc_title=f"ROC (one-vs-rest), {name}, test set",
        save_dir=out_dir,
    )
    metrics["seed"] = seed
    metrics["parameters"] = model.count_params()
    metrics["epochs_run"] = len(history.history["loss"])
    metrics["best_val_balanced_accuracy"] = max(history.history["val_balanced_accuracy"])
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
