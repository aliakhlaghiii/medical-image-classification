# feedforward_mnist_classification.py
import numpy as np
import tensorflow as tf
from tensorflow import keras
from matplotlib import pyplot as plt

from classification_eval import binary_eval, multiclass_eval


# =========================
# 1) CONFIG (edit quickly in exam)
# =========================
RANDOM_SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.1          # from training set
USE_EARLY_STOPPING = True
PATIENCE = 5

# Feedforward architecture (no CNN)
HIDDEN_UNITS = [256, 128]
DROPOUT_RATES = [0.3, 0.2]  # same length as HIDDEN_UNITS or empty []
ACTIVATION = "relu"

# EXAM TODO MAP (quick anchors to search):
# - [EXAM_TODO_OPTIMIZER] where to switch optimizer / add momentum
# - [EXAM_TODO_REGULARIZATION] where to add L1/L2 weight penalty
# - [EXAM_TODO_DROPOUT] where to enable/disable dropout
# - [EXAM_TODO_ALTERNATIVE] other common options (BatchNorm, LR schedule, etc.)

# =========================
# CHANGE HERE (binary vs multiclass)
# =========================
# TASK_MODE:
# - "multiclass": normal MNIST 10 classes (0..9)
# - "binary": one-vs-rest using POSITIVE_DIGIT
TASK_MODE = "multiclass"
POSITIVE_DIGIT = 0

# Label mode for multiclass only:
# "sparse" -> y labels are integers 0..num_classes-1
# "onehot" -> y labels are one-hot vectors
LABEL_MODE = "sparse"

# Optional normalization mode:
# "auto_255" divides by 255 if max value > 1.0
# "none" keeps input as is
NORMALIZATION = "auto_255"


# =========================
# 2) REPRODUCIBILITY
# =========================
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# =========================
# 3) DATA LOADING (MNIST default)
#    Replace this block for other multiclass datasets.
# =========================
def load_data():
    # Example: MNIST
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    if TASK_MODE == "binary":
        y_train = (y_train == POSITIVE_DIGIT).astype(np.int32)
        y_test = (y_test == POSITIVE_DIGIT).astype(np.int32)
    return (x_train, y_train), (x_test, y_test)


# =========================
# 4) PREPROCESSING UTILITIES
# =========================
def preprocess_x(x):
    x = np.asarray(x, dtype=np.float32)
    # Flatten any non-batch dimensions: (N, d1, d2, ...) -> (N, D)
    x = x.reshape(x.shape[0], -1)

    if NORMALIZATION == "auto_255":
        if np.max(x) > 1.0:
            x = x / 255.0
    return x


def preprocess_y(y, num_classes=None):
    y = np.asarray(y)
    if TASK_MODE == "binary":
        return y.astype(np.float32).reshape(-1, 1)
    if LABEL_MODE == "sparse":
        # expected shape: (N,)
        return y.astype(np.int32)
    elif LABEL_MODE == "onehot":
        if y.ndim == 1:
            if num_classes is None:
                num_classes = int(np.max(y)) + 1
            y = keras.utils.to_categorical(y, num_classes=num_classes)
        return y.astype(np.float32)
    else:
        raise ValueError("LABEL_MODE must be 'sparse' or 'onehot'")


def infer_num_classes(y_train, y_test):
    # Works for sparse labels and one-hot labels
    if TASK_MODE == "binary":
        return 1
    if y_train.ndim == 1:
        return int(max(np.max(y_train), np.max(y_test))) + 1
    return y_train.shape[1]


# =========================
# 5) MODEL
# =========================
def build_feedforward_model(input_dim, num_classes):
    layers = [keras.layers.Input(shape=(input_dim,), name="input")]

    for i, units in enumerate(HIDDEN_UNITS):
        # [EXAM_TODO_REGULARIZATION]
        # Alternative: add kernel_regularizer to Dense layers, for example:
        # keras.layers.Dense(
        #     units,
        #     activation=ACTIVATION,
        #     kernel_regularizer=keras.regularizers.L2(1e-4),
        #     name=f"dense_{i+1}",
        # )
        layers.append(
            keras.layers.Dense(units, activation=ACTIVATION, name=f"dense_{i+1}")
        )
        # [EXAM_TODO_DROPOUT]
        # Alternative: set DROPOUT_RATES[i] = 0.0 to disable, or larger value to increase regularization.
        if i < len(DROPOUT_RATES) and DROPOUT_RATES[i] > 0:
            layers.append(
                keras.layers.Dropout(DROPOUT_RATES[i], name=f"dropout_{i+1}")
            )
        # [EXAM_TODO_ALTERNATIVE]
        # Alternative: add BatchNormalization between Dense and Dropout:
        # layers.append(keras.layers.BatchNormalization(name=f"bn_{i+1}"))

    # CHANGE HERE:
    # - binary    -> Dense(1, sigmoid)
    # - multiclass -> Dense(num_classes, softmax)
    if TASK_MODE == "binary":
        layers.append(keras.layers.Dense(1, activation="sigmoid", name="output"))
    else:
        layers.append(
            keras.layers.Dense(num_classes, activation="softmax", name="output")
        )

    model = keras.Sequential(layers, name="feedforward_multiclass")
    return model


def compile_model(model):
    # CHANGE HERE:
    # output/loss/metric must match task mode.
    if TASK_MODE == "binary":
        loss_fn = keras.losses.BinaryCrossentropy()
        acc_metric = keras.metrics.BinaryAccuracy(name="accuracy")
    elif LABEL_MODE == "sparse":
        loss_fn = keras.losses.SparseCategoricalCrossentropy()
        acc_metric = keras.metrics.SparseCategoricalAccuracy(name="accuracy")
    else:
        loss_fn = keras.losses.CategoricalCrossentropy()
        acc_metric = keras.metrics.CategoricalAccuracy(name="accuracy")

    # [EXAM_TODO_OPTIMIZER]
    # Default: Adam. Alternative with momentum:
    # optimizer = keras.optimizers.SGD(learning_rate=LEARNING_RATE, momentum=0.9, nesterov=True)
    # Alternative: RMSprop -> keras.optimizers.RMSprop(learning_rate=LEARNING_RATE, momentum=0.9)
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[acc_metric],
    )


# =========================
# 6) CALLBACK: evaluate test set each epoch
# =========================
class TestMetricsCallback(keras.callbacks.Callback):
    def __init__(self, x_test, y_test):
        super().__init__()
        self.x_test = x_test
        self.y_test = y_test
        self.test_losses = []
        self.test_accuracies = []

    def on_epoch_end(self, epoch, logs=None):
        results = self.model.evaluate(
            self.x_test, self.y_test, verbose=0, return_dict=True
        )
        self.test_losses.append(results["loss"])
        self.test_accuracies.append(results["accuracy"])


# =========================
# 7) PLOTTING
# =========================
def plot_curves(history, test_callback):
    epochs_range = range(1, len(history.history["loss"]) + 1)

    # Loss plot
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history.history["loss"], "r-", label="train_loss")
    plt.plot(epochs_range, history.history["val_loss"], "g-", label="val_loss")
    plt.plot(epochs_range, test_callback.test_losses, "b-", label="test_loss")
    plt.title("Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Accuracy plot
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history.history["accuracy"], "r-", label="train_acc")
    plt.plot(epochs_range, history.history["val_accuracy"], "g-", label="val_acc")
    plt.plot(epochs_range, test_callback.test_accuracies, "b-", label="test_acc")
    plt.title("Accuracy per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# =========================
# 8) MAIN
# =========================
def main():
    (x_train, y_train), (x_test, y_test) = load_data()

    x_train = preprocess_x(x_train)
    x_test = preprocess_x(x_test)

    # For onehot multiclass mode we may need num_classes first
    if TASK_MODE == "multiclass" and LABEL_MODE == "onehot" and y_train.ndim == 1:
        num_classes_tmp = int(max(np.max(y_train), np.max(y_test))) + 1
    else:
        num_classes_tmp = None

    y_train = preprocess_y(y_train, num_classes=num_classes_tmp)
    y_test = preprocess_y(y_test, num_classes=num_classes_tmp)

    num_classes = infer_num_classes(y_train, y_test)
    input_dim = x_train.shape[1]

    print(f"x_train: {x_train.shape}, y_train: {y_train.shape}")
    print(f"x_test : {x_test.shape}, y_test : {y_test.shape}")
    print(f"TASK_MODE={TASK_MODE}, input_dim={input_dim}, num_classes={num_classes}")
    if TASK_MODE == "binary":
        print(f"Binary setup: digit {POSITIVE_DIGIT} vs all")

    model = build_feedforward_model(input_dim, num_classes)
    compile_model(model)
    model.summary()

    callbacks = []
    if USE_EARLY_STOPPING:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=PATIENCE,
                restore_best_weights=True
            )
        )
    # [EXAM_TODO_ALTERNATIVE]
    # Alternative callbacks:
    # callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2))
    # callbacks.append(keras.callbacks.ModelCheckpoint("best_ff_mnist.keras", save_best_only=True))

    test_cb = TestMetricsCallback(x_test, y_test)
    callbacks.append(test_cb)

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VAL_SPLIT,
        callbacks=callbacks,
        verbose=1
    )

    # Final test evaluation
    final_test = model.evaluate(x_test, y_test, verbose=0, return_dict=True)
    print("\nFinal Test Results")
    print(f"Test Loss: {final_test['loss']:.4f}")
    print(f"Test Accuracy: {final_test['accuracy']:.4f}")

    y_score = model.predict(x_test, verbose=0)
    if TASK_MODE == "multiclass":
        if LABEL_MODE == "onehot":
            y_true_eval = np.argmax(y_test, axis=1)
        else:
            y_true_eval = np.asarray(y_test).astype(int).ravel()
        digit_labels = [str(i) for i in range(num_classes)]
        multiclass_eval(
            y_true_eval,
            y_score,
            digit_labels,
            cm_title="MNIST (FF) confusion matrix",
            roc_title="MNIST (FF) ROC (one-vs-rest)",
        )
    else:
        binary_eval(
            np.asarray(y_test).astype(int).ravel(),
            y_score,
            class_labels=(f"not {POSITIVE_DIGIT}", f"digit {POSITIVE_DIGIT}"),
            threshold=0.5,
            cm_title="MNIST (FF) binary confusion matrix",
            roc_title="MNIST (FF) binary ROC",
        )

    # Plots: train/val/test for loss + accuracy
    plot_curves(history, test_cb)


if __name__ == "__main__":
    main()