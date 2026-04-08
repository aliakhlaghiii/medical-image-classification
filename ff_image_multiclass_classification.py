import numpy as np
import tensorflow as tf
from tensorflow import keras
from matplotlib import pyplot as plt

# =========================
# CONFIG
# =========================
SEED = 42
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

USE_EARLY_STOPPING = True
PATIENCE = 5

HIDDEN_UNITS = [256, 128]
DROPOUT_RATES = [0.3, 0.2]
ACTIVATION = "relu"

ROOT = "..."
TRAIN_DIR = f"{ROOT}/train"
VAL_DIR   = f"{ROOT}/val"
TEST_DIR  = f"{ROOT}/test"

IMG_SIZE = (128, 128)
NUM_CHANNELS = 3
NORMALIZE = True

AUTOTUNE = tf.data.AUTOTUNE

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

# =========================
# PREPROCESS (normalize + flatten)
# =========================
def preprocess(images, labels):
    images = tf.cast(images, tf.float32)
    
    if NORMALIZE:
        images = images / 255.0

    images = tf.reshape(images, [tf.shape(images)[0], -1])
    return images, labels

train_ds = train_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
val_ds   = val_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
test_ds  = test_ds.map(preprocess, num_parallel_calls=AUTOTUNE)

train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)
test_ds  = test_ds.cache().prefetch(AUTOTUNE)

# =========================
# MODEL
# =========================
input_dim = IMG_SIZE[0] * IMG_SIZE[1] * NUM_CHANNELS
print("Input dim:", input_dim)

layers_list = [keras.layers.Input(shape=(input_dim,))]

for i, units in enumerate(HIDDEN_UNITS):
    layers_list.append(keras.layers.Dense(units, activation=ACTIVATION))
    
    if i < len(DROPOUT_RATES) and DROPOUT_RATES[i] > 0:
        layers_list.append(keras.layers.Dropout(DROPOUT_RATES[i]))

layers_list.append(keras.layers.Dense(num_classes, activation="softmax"))

model = keras.Sequential(layers_list)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

model.summary()

# =========================
# CALLBACK (test per epoch)
# =========================
class TestCallback(keras.callbacks.Callback):
    def __init__(self, test_ds):
        self.test_ds = test_ds
        self.test_losses = []
        self.test_accs = []

    def on_epoch_end(self, epoch, logs=None):
        res = self.model.evaluate(self.test_ds, verbose=0)
        self.test_losses.append(res[0])
        self.test_accs.append(res[1])

test_cb = TestCallback(test_ds)

callbacks = [test_cb]

if USE_EARLY_STOPPING:
    callbacks.append(
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True
        )
    )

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

# =========================
# PLOTS
# =========================
epochs_range = range(1, len(history.history["loss"]) + 1)

plt.figure()
plt.plot(epochs_range, history.history["loss"], label="train_loss")
plt.plot(epochs_range, history.history["val_loss"], label="val_loss")
plt.plot(epochs_range, test_cb.test_losses, label="test_loss")
plt.legend()
plt.title("Loss")
plt.show()

plt.figure()
plt.plot(epochs_range, history.history["accuracy"], label="train_acc")
plt.plot(epochs_range, history.history["val_accuracy"], label="val_acc")
plt.plot(epochs_range, test_cb.test_accs, label="test_acc")
plt.legend()
plt.title("Accuracy")
plt.show()