"""
Feedforward network on flattened pixels, for skin lesion classification.

It has no convolutions, so it is the baseline that shows what the CNN adds.
Run prepare_data.py first. Then: python ff_image_classification.py --seed 42
"""

import argparse

import tensorflow as tf
from tensorflow import keras

from load_split_dataset import balanced_class_weights, load_split_dataset
from training import report, train

IMG_SIZE = (112, 112)
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
HIDDEN_UNITS = [256, 128, 64, 32]
ACTIVATIONS = ["mish", "relu", "relu", "relu"]
DROPOUT_RATES = [0.3, 0.2, 0.2, 0.1]


def build_model(num_classes):
    layers = [
        keras.layers.Input(shape=(*IMG_SIZE, 3)),
        keras.layers.Rescaling(1.0 / 255),
        keras.layers.Flatten(),
    ]
    for units, activation, rate in zip(HIDDEN_UNITS, ACTIVATIONS, DROPOUT_RATES):
        layers.append(keras.layers.Dense(units, activation=activation))
        layers.append(keras.layers.Dropout(rate))
    layers.append(keras.layers.Dense(num_classes, activation="softmax"))
    return keras.Sequential(layers, name="image_feedforward")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    keras.utils.set_random_seed(args.seed)

    train_ds, val_ds, test_ds, class_names = load_split_dataset(
        args.data_dir, IMG_SIZE, BATCH_SIZE, args.seed
    )
    train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)

    model = build_model(len(class_names))
    model.summary()
    model.compile(
        optimizer=keras.optimizers.SGD(
            learning_rate=LEARNING_RATE, momentum=0.9, clipnorm=1.0
        ),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    history = train(
        model,
        train_ds,
        val_ds,
        epochs=args.epochs,
        class_weight=balanced_class_weights(args.data_dir, class_names),
    )
    report(model, history, test_ds, class_names, name="feedforward", seed=args.seed)


if __name__ == "__main__":
    main()
