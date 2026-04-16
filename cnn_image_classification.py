"""
CNN Image Classification (binary or multiclass)
Change the CONFIG section marked with "CHANGE HERE".
"""

import tensorflow as tf
from tensorflow import keras as krs
from matplotlib import pyplot as plt
from classification_eval import (
    binary_eval,
    collect_labels_from_tf_dataset,
    multiclass_eval,
    predict_tf_dataset,
)

SEED = 42
AUTOTUNE = tf.data.AUTOTUNE
IMG_SIZE = (112, 112)
BATCH_SIZE = 20
EPOCHS = 20

# EXAM TODO MAP (quick anchors to search):
# - [EXAM_TODO_OPTIMIZER] where to switch optimizer / add momentum
# - [EXAM_TODO_REGULARIZATION] where to add L1/L2
# - [EXAM_TODO_DROPOUT] where to tune dropout rates
# - [EXAM_TODO_ALTERNATIVE] extra methods (augmentation, schedulers, etc.)

# =========================
# CONFIG - CHANGE HERE
# =========================
# "binary"   -> exactly 2 classes
# "multiclass" -> 3+ classes
TASK_MODE = "binary"

# CHANGE HERE: set dataset folders.
TRAIN_DIR = "dogs-vs-cats/train"
TEST_DIR = "dogs-vs-cats/test"
VAL_SPLIT = 0.25


# =========================
# DATA
# =========================
train_ds = krs.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
    validation_split=VAL_SPLIT,
    subset="training",
    label_mode="int",
)

val_ds = krs.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
    validation_split=VAL_SPLIT,
    subset="validation",
    label_mode="int",
)

test_ds = krs.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="int",
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Class names:", class_names)
print("num_classes:", num_classes)

if TASK_MODE == "binary" and num_classes != 2:
    raise ValueError("TASK_MODE='binary' requires exactly 2 classes.")
if TASK_MODE == "multiclass" and num_classes < 3:
    raise ValueError("TASK_MODE='multiclass' requires at least 3 classes.")

train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)


# =========================
# PREPROCESS
# =========================
preproc = krs.Sequential(
    [
        krs.layers.InputLayer(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input"),
        krs.layers.Rescaling(1.0 / 255),
        krs.layers.RandomFlip("horizontal"),
        krs.layers.RandomContrast(0.2),
        krs.layers.RandomRotation(0.05),
        krs.layers.RandomZoom(height_factor=(-0.1, 0.1)),
    ],
    name="preproc",
)


# =========================
# MODEL
# =========================
model_layers = [
    preproc,
    # [EXAM_TODO_REGULARIZATION]
    # Alternative examples:
    # krs.layers.Conv2D(32, (3, 3), activation="relu", kernel_regularizer=krs.regularizers.L2(1e-4))
    # krs.layers.Conv2D(32, (3, 3), activation="relu", kernel_regularizer=krs.regularizers.L1L2(l1=1e-6, l2=1e-4))
    krs.layers.Conv2D(32, (3, 3), activation="relu"),
    krs.layers.Conv2D(32, (3, 3), activation="relu"),
    # [EXAM_TODO_DROPOUT]
    # Alternative: increase/decrease SpatialDropout2D rate depending on overfitting.
    krs.layers.SpatialDropout2D(0.1),
    krs.layers.MaxPooling2D(pool_size=(2, 2)),
    krs.layers.Conv2D(64, (3, 3), activation="relu"),
    krs.layers.Conv2D(64, (2, 2), activation="relu"),
    krs.layers.MaxPooling2D(pool_size=(2, 2)),
    krs.layers.Flatten(),
    krs.layers.Dropout(0.1),
    krs.layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=krs.regularizers.L1L2(l1=1e-5, l2=1e-4),
    ),
    krs.layers.Dropout(0.1),
    krs.layers.Dense(16, activation="relu"),
    # [EXAM_TODO_ALTERNATIVE]
    # Alternative examples:
    # krs.layers.BatchNormalization()
    # krs.layers.Activation("relu")
]

# CHANGE HERE:
# - binary    -> Dense(1, sigmoid)
# - multiclass -> Dense(num_classes, softmax)
if TASK_MODE == "binary":
    model_layers.append(krs.layers.Dense(1, activation="sigmoid"))
else:
    model_layers.append(krs.layers.Dense(num_classes, activation="softmax"))

model = krs.Sequential(model_layers, name="image_cnn")
model.summary()


# =========================
# COMPILE - CHANGE HERE
# =========================
# IMPORTANT: output layer, loss, and metric must match TASK_MODE.
if TASK_MODE == "binary":
    model.compile(
        loss=krs.losses.BinaryCrossentropy(),
        # [EXAM_TODO_OPTIMIZER]
        # Default: Adam. Alternative with momentum:
        # optimizer=krs.optimizers.SGD(learning_rate=1e-3, momentum=0.9, nesterov=True)
        optimizer=krs.optimizers.Adam(),
        metrics=[krs.metrics.BinaryAccuracy(name="accuracy")],
    )
else:
    model.compile(
        loss=krs.losses.SparseCategoricalCrossentropy(),
        # [EXAM_TODO_OPTIMIZER]
        # Same alternatives apply here for multiclass.
        optimizer=krs.optimizers.Adam(),
        metrics=[krs.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

callbacks = [
    krs.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    krs.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, verbose=1
    ),
    krs.callbacks.ModelCheckpoint(
        filepath="best_model.keras", monitor="val_loss", save_best_only=True, verbose=1
    ),
]
# [EXAM_TODO_ALTERNATIVE]
# Optional callback alternatives:
# callbacks.append(krs.callbacks.LearningRateScheduler(lambda epoch, lr: lr * 0.95))

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

test_loss, test_acc = model.evaluate(test_ds)
print("Test loss:", test_loss)
print("Test acc :", test_acc)

# ----- Confusion matrix, recall/precision, ROC (test set) -----
y_true = collect_labels_from_tf_dataset(test_ds)
y_score = predict_tf_dataset(model, test_ds)
if TASK_MODE == "multiclass":
    multiclass_eval(
        y_true,
        y_score,
        list(class_names),
        cm_title="Confusion matrix (true class code → predicted)",
        roc_title="ROC curves (one-vs-rest)",
    )
else:
    binary_eval(
        y_true,
        y_score,
        class_labels=list(class_names),
        threshold=0.5,
        cm_title="Confusion matrix",
        roc_title="ROC curve",
    )

plt.figure()
plt.plot(history.history.get("loss", []), label="train_loss")
plt.plot(history.history.get("val_loss", []), label="val_loss")
plt.legend()
plt.xlabel("epoch")
plt.ylabel("loss")
plt.show()

plt.figure()
plt.plot(history.history.get("accuracy", []), label="train_acc")
plt.plot(history.history.get("val_accuracy", []), label="val_acc")
plt.legend()
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.show()
