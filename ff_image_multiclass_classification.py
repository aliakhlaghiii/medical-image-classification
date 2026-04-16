import numpy as np
import tensorflow as tf
from tensorflow import keras
from matplotlib import pyplot as plt

from classification_eval import (
    binary_eval,
    collect_labels_from_tf_dataset,
    multiclass_eval,
    predict_tf_dataset,
)

# =========================
# CONFIG
# =========================
SEED = 42
EPOCHS = 2
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
USE_EARLY_STOPPING = True
PATIENCE = 5
HIDDEN_UNITS = [256, 128]
DROPOUT_RATES = [0.3, 0.2]
ACTIVATION = "relu"
ROOT = "/homes/aakhlaghi/Desktop/..."
TRAIN_DIR = f"{ROOT}/train"
VAL_DIR   = f"{ROOT}/val"
TEST_DIR  = f"{ROOT}/test"
IMG_SIZE = (128, 128)
NUM_CHANNELS = 3
NORMALIZE = True
AUTOTUNE = tf.data.AUTOTUNE

# EXAM TODO MAP (quick anchors to search):
# - [EXAM_TODO_OPTIMIZER] where to change optimizer / momentum
# - [EXAM_TODO_REGULARIZATION] where to add L1/L2
# - [EXAM_TODO_DROPOUT] where to tune/remove dropout
# - [EXAM_TODO_ALTERNATIVE] other possible approaches

# =========================
# CHANGE HERE (binary vs multiclass)
# =========================
# "binary"   -> exactly 2 classes in folders
# "multiclass" -> 3+ classes in folders
TASK_MODE = "multiclass"

# =========================
# REPRODUCIBILITY
# =========================
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================
# LOAD DATA
# =========================
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED
)

val_ds = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)
print("Number of classes:", num_classes)

if TASK_MODE == "binary" and num_classes != 2:
    raise ValueError("TASK_MODE='binary' requires exactly 2 classes.")
if TASK_MODE == "multiclass" and num_classes < 3:
    raise ValueError("TASK_MODE='multiclass' requires at least 3 classes.")

# =========================
# PREPROCESS
# =========================
def preprocess(images, labels):
    images = tf.cast(images, tf.float32)
    if NORMALIZE:
        images = images / 255.0
    images = tf.reshape(images, [tf.shape(images)[0], -1])
    return images, labels

train_ds = train_ds.map(preprocess, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
val_ds   = val_ds.map(preprocess,   num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
test_ds  = test_ds.map(preprocess,  num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)

# =========================
# MODEL
# =========================
input_dim = IMG_SIZE[0] * IMG_SIZE[1] * NUM_CHANNELS
print("Input dim:", input_dim)

model = keras.Sequential([
    keras.layers.Input(shape=(input_dim,)),

    # hidden layer 1
    # [EXAM_TODO_REGULARIZATION]
    # Alternative:
    # keras.layers.Dense(256, activation="mish", kernel_regularizer=keras.regularizers.L2(1e-4)),
    keras.layers.Dense(256, activation="mish"),
    # [EXAM_TODO_DROPOUT]
    # Alternative: change rate (0.0 disables dropout; higher means stronger regularization).
    keras.layers.Dropout(0.3),

    # hidden layer 2
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.2),

    # hidden layer 3
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dropout(0.2),

    # hidden layer 4
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dropout(0.1),
    # [EXAM_TODO_ALTERNATIVE]
    # Alternative: add BatchNormalization between Dense and Dropout.
    # keras.layers.BatchNormalization(),

    # CHANGE HERE:
    # - binary     -> Dense(1, sigmoid)
    # - multiclass -> Dense(num_classes, softmax)
    keras.layers.Dense(1, activation="sigmoid") if TASK_MODE == "binary"
    else keras.layers.Dense(num_classes, activation="softmax")
])

# CHANGE HERE:
# output/loss/metric must match the task mode.
if TASK_MODE == "binary":
    model.compile(
        # [EXAM_TODO_OPTIMIZER]
        # Default here uses SGD+momentum.
        # Alternative optimizer examples:
        # optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE)
        # optimizer=keras.optimizers.RMSprop(learning_rate=LEARNING_RATE, momentum=0.9)
        optimizer=keras.optimizers.SGD(
            learning_rate=LEARNING_RATE,
            momentum=0.9,
            clipnorm=1.0,
        ),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy")],
    )
else:
    model.compile(
        # [EXAM_TODO_OPTIMIZER]
        # Same alternatives apply here for multiclass case.
        optimizer=keras.optimizers.SGD(
            learning_rate=LEARNING_RATE,
            momentum=0.9,
            clipnorm=1.0,
        ),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

model.summary()

# =========================
# CALLBACKS
# =========================
callbacks = [
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )
]
# [EXAM_TODO_ALTERNATIVE]
# Optional: save best model during training
# callbacks.append(keras.callbacks.ModelCheckpoint("best_ff_image.keras", save_best_only=True))

# =========================
# TRAIN
# =========================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# =========================
# FINAL TEST
# =========================
test_loss, test_acc = model.evaluate(test_ds)
print("Final Test Loss:", test_loss)
print("Final Test Acc :", test_acc)

# ----- Confusion matrix, recall/precision, ROC (test set) -----
y_true = collect_labels_from_tf_dataset(test_ds)
y_score = predict_tf_dataset(model, test_ds)
if TASK_MODE == "multiclass":
    multiclass_eval(
        y_true,
        y_score,
        list(class_names),
        cm_title="Confusion matrix (FF images)",
        roc_title="ROC (one-vs-rest, FF images)",
    )
else:
    binary_eval(
        y_true,
        y_score,
        class_labels=list(class_names),
        threshold=0.5,
        cm_title="Confusion matrix (FF images, binary)",
        roc_title="ROC (FF images, binary)",
    )

# =========================
# PLOTS
# =========================
epochs_range = range(1, len(history.history["loss"]) + 1)

plt.figure()
plt.plot(epochs_range, history.history["loss"], label="train_loss")
plt.plot(epochs_range, history.history["val_loss"], label="val_loss")
plt.legend()
plt.title("Loss")
plt.show()

plt.figure()
plt.plot(epochs_range, history.history["accuracy"], label="train_acc")
plt.plot(epochs_range, history.history["val_accuracy"], label="val_acc")
plt.legend()
plt.title("Accuracy")
plt.show()