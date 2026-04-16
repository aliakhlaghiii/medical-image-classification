"""
CNN for MNIST with a mode switch:
- Multiclass: digits 0..9
- Binary: target digit vs all others
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from matplotlib import pyplot as plt

from classification_eval import binary_eval, multiclass_eval


# =========================
# CONFIG
# =========================
SEED = 42
EPOCHS = 8
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.1
USE_EARLY_STOPPING = True
PATIENCE = 3

# EXAM TODO MAP (quick anchors to search):
# - [EXAM_TODO_OPTIMIZER] where to switch optimizer / add momentum
# - [EXAM_TODO_REGULARIZATION] where to add L1/L2 penalties
# - [EXAM_TODO_DROPOUT] where to tune/remove dropout
# - [EXAM_TODO_ALTERNATIVE] other options (BatchNorm, callbacks, etc.)

# =========================
# CHANGE HERE (binary vs multiclass)
# =========================
# TASK_MODE:
# - "multiclass": 10 classes (0..9)
# - "binary": target digit vs all other digits
TASK_MODE = "multiclass"
POSITIVE_DIGIT = 0  # used only when TASK_MODE == "binary"


# =========================
# REPRODUCIBILITY
# =========================
np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_and_preprocess_data():
    """Load MNIST and preprocess inputs/labels according to task mode."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Normalize to [0, 1] and add channel dimension for CNN: (N, 28, 28, 1)
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    if TASK_MODE == "multiclass":
        y_train = y_train.astype(np.int32)
        y_test = y_test.astype(np.int32)
        num_classes = 10
    elif TASK_MODE == "binary":
        # One-vs-rest labeling: POSITIVE_DIGIT -> 1, all others -> 0
        y_train = (y_train == POSITIVE_DIGIT).astype(np.float32)
        y_test = (y_test == POSITIVE_DIGIT).astype(np.float32)
        num_classes = 1
    else:
        raise ValueError("TASK_MODE must be 'multiclass' or 'binary'")

    return (x_train, y_train), (x_test, y_test), num_classes


def build_cnn(num_classes):
    """Create CNN architecture based on output mode."""
    model = keras.Sequential(name="mnist_cnn")
    model.add(keras.layers.Input(shape=(28, 28, 1), name="input"))

    # [EXAM_TODO_REGULARIZATION]
    # Alternative: add weight penalty in Conv2D/Dense:
    # keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_regularizer=keras.regularizers.L2(1e-4))
    model.add(keras.layers.Conv2D(32, (3, 3), activation="relu"))
    model.add(keras.layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(keras.layers.Conv2D(64, (3, 3), activation="relu"))
    model.add(keras.layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(keras.layers.Flatten())
    model.add(keras.layers.Dense(128, activation="relu"))
    # [EXAM_TODO_DROPOUT]
    # Alternative: Dropout(0.0) effectively disables it; larger rate gives stronger regularization.
    model.add(keras.layers.Dropout(0.2))
    # [EXAM_TODO_ALTERNATIVE]
    # Alternative: add BatchNorm before Dropout:
    # model.add(keras.layers.BatchNormalization())

    # CHANGE HERE:
    # - multiclass -> Dense(10, softmax)
    # - binary     -> Dense(1, sigmoid)
    if TASK_MODE == "multiclass":
        model.add(keras.layers.Dense(num_classes, activation="softmax", name="output"))
    else:
        model.add(keras.layers.Dense(1, activation="sigmoid", name="output"))

    return model


def compile_model(model):
    """Compile with correct loss/metrics for selected mode."""
    # CHANGE HERE:
    # output/loss/metric must always match TASK_MODE.
    if TASK_MODE == "multiclass":
        loss_fn = keras.losses.SparseCategoricalCrossentropy()
        metrics = [keras.metrics.SparseCategoricalAccuracy(name="accuracy")]
    else:
        loss_fn = keras.losses.BinaryCrossentropy()
        metrics = [keras.metrics.BinaryAccuracy(name="accuracy")]

    # [EXAM_TODO_OPTIMIZER]
    # Default Adam. Alternative with momentum:
    # optimizer = keras.optimizers.SGD(learning_rate=LEARNING_RATE, momentum=0.9, nesterov=True)
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=metrics,
    )


def plot_curves(history):
    """Plot train/validation loss and accuracy."""
    plt.figure()
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.title("Loss")
    plt.show()

    plt.figure()
    plt.plot(history.history["accuracy"], label="train_acc")
    plt.plot(history.history["val_accuracy"], label="val_acc")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.title("Accuracy")
    plt.show()


def main():
    (x_train, y_train), (x_test, y_test), num_classes = load_and_preprocess_data()

    print("x_train:", x_train.shape, "y_train:", y_train.shape)
    print("x_test :", x_test.shape, "y_test :", y_test.shape)
    print("TASK_MODE:", TASK_MODE)
    if TASK_MODE == "binary":
        print("Binary setup: digit", POSITIVE_DIGIT, "vs all others")
        print("Positive ratio (train):", float(np.mean(y_train)))
        print("Positive ratio (test):", float(np.mean(y_test)))

    model = build_cnn(num_classes)
    compile_model(model)
    model.summary()

    callbacks = []
    if USE_EARLY_STOPPING:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=PATIENCE,
                restore_best_weights=True,
            )
        )
    # [EXAM_TODO_ALTERNATIVE]
    # Optional training alternatives:
    # callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1))
    # callbacks.append(keras.callbacks.ModelCheckpoint("best_cnn_mnist.keras", save_best_only=True))

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print("\nFinal test loss:", round(float(test_loss), 4))
    print("Final test acc :", round(float(test_acc), 4))

    y_score = model.predict(x_test, verbose=0)
    if TASK_MODE == "multiclass":
        digit_labels = [str(i) for i in range(10)]
        multiclass_eval(
            y_test,
            y_score,
            digit_labels,
            cm_title="MNIST confusion matrix",
            roc_title="MNIST ROC (one-vs-rest)",
        )
    else:
        y_true_bin = y_test.astype(np.int32).ravel()
        binary_eval(
            y_true_bin,
            y_score,
            class_labels=(f"not {POSITIVE_DIGIT}", f"digit {POSITIVE_DIGIT}"),
            threshold=0.5,
            cm_title="MNIST binary confusion matrix",
            roc_title="MNIST binary ROC",
        )

    plot_curves(history)


if __name__ == "__main__":
    main()
