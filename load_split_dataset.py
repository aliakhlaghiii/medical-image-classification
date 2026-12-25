"""Load an image folder that is already split into train/, val/ and test/."""

from pathlib import Path

import numpy as np
from tensorflow import keras


def load_split_dataset(root, image_size, batch_size, seed):
    """Return train, validation and test datasets plus the class names."""
    datasets = []
    for split in ("train", "val", "test"):
        datasets.append(
            keras.utils.image_dataset_from_directory(
                Path(root) / split,
                labels="inferred",  # labels come from the subfolder names
                label_mode="int",
                image_size=image_size,
                batch_size=batch_size,
                shuffle=(split == "train"),
                seed=seed,
            )
        )
    return (*datasets, datasets[0].class_names)


def balanced_class_weights(root, class_names):
    """Weight each class by the inverse of its share of the training images."""
    counts = np.array(
        [len(list((Path(root) / "train" / name).iterdir())) for name in class_names]
    )
    weights = counts.sum() / (len(counts) * counts)
    return {i: float(w) for i, w in enumerate(weights)}
