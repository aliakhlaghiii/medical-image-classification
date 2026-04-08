# PSEUDOCODE TEMPLATE: folder already split as train/ val/ test/

import tensorflow as tf
from tensorflow import keras

# 1) Paths
ROOT = "flowers"
TRAIN_DIR = f"{ROOT}/train"
VAL_DIR   = f"{ROOT}/val"
TEST_DIR  = f"{ROOT}/test"

# 2) Basic config
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# 3) Load datasets from each split folder
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",      # labels from subfolder names
    label_mode="int",       # integer labels: 0..C-1 (good for sparse loss)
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

# 4) (Optional) performance pipeline
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)
test_ds  = test_ds.cache().prefetch(AUTOTUNE)

# 5) Check classes
print("classes:", train_ds.class_names)

# 6) Train
# model.fit(train_ds, validation_data=val_ds, epochs=...)

# 7) Final test
# model.evaluate(test_ds)