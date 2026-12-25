"""
Convolutional network, trained from scratch, for skin lesion classification.

Run prepare_data.py first. Then: python cnn_image_classification.py --seed 42
"""

import argparse

import tensorflow as tf
from tensorflow import keras as krs

from load_split_dataset import balanced_class_weights, load_split_dataset
from training import report, train

IMG_SIZE = (112, 112)
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3


def conv_block(filters, kernel_size):
    """Convolution, batch normalization, ReLU.

    Without batch normalization, one of three training runs got stuck
    predicting a single class. The bias is left out because batch
    normalization has its own offset.
    """
    return [
        krs.layers.Conv2D(filters, kernel_size, use_bias=False),
        krs.layers.BatchNormalization(),
        krs.layers.Activation("relu"),
    ]


def build_model(num_classes):
    # Augmentation runs only during training. A dermoscopy photo has no fixed
    # "up", so flips in both directions and rotations keep the label valid.
    preproc = krs.Sequential(
        [
            krs.layers.InputLayer(shape=(*IMG_SIZE, 3), name="input"),
            krs.layers.Rescaling(1.0 / 255),
            krs.layers.RandomFlip("horizontal_and_vertical"),
            krs.layers.RandomContrast(0.2),
            krs.layers.RandomRotation(0.05),
            krs.layers.RandomZoom(height_factor=(-0.1, 0.1)),
        ],
        name="preproc",
    )
    return krs.Sequential(
        [
            preproc,
            *conv_block(32, (3, 3)),
            *conv_block(32, (3, 3)),
            krs.layers.SpatialDropout2D(0.1),
            krs.layers.MaxPooling2D(pool_size=(2, 2)),
            *conv_block(64, (3, 3)),
            *conv_block(64, (2, 2)),
            krs.layers.MaxPooling2D(pool_size=(2, 2)),
            krs.layers.Flatten(),
            krs.layers.Dropout(0.1),
            krs.layers.Dense(
                64,
                use_bias=False,
                kernel_regularizer=krs.regularizers.L1L2(l1=1e-5, l2=1e-4),
            ),
            krs.layers.BatchNormalization(),
            krs.layers.Activation("relu"),
            krs.layers.Dropout(0.1),
            krs.layers.Dense(16, activation="relu"),
            krs.layers.Dense(num_classes, activation="softmax"),
        ],
        name="image_cnn",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    krs.utils.set_random_seed(args.seed)

    train_ds, val_ds, test_ds, class_names = load_split_dataset(
        args.data_dir, IMG_SIZE, BATCH_SIZE, args.seed
    )
    train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)

    model = build_model(len(class_names))
    model.summary()
    model.compile(
        optimizer=krs.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=krs.losses.SparseCategoricalCrossentropy(),
        metrics=[krs.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    history = train(
        model,
        train_ds,
        val_ds,
        epochs=args.epochs,
        class_weight=balanced_class_weights(args.data_dir, class_names),
    )
    report(model, history, test_ds, class_names, name="cnn", seed=args.seed)


if __name__ == "__main__":
    main()
