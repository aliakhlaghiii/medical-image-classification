"""
Download the ISIC 2018 Task 3 skin lesion images (HAM10000) and build
data/train, data/val and data/test with one subfolder per diagnosis.

- Training images are split into train and validation BY LESION. Many lesions
  were photographed more than once, so a split by image would put photos of the
  same lesion on both sides and make the validation score look too good.
- The test set is the official challenge test set, used only for the final score.
"""

import argparse
import csv
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

BASE_URL = "https://isic-archive.s3.amazonaws.com/challenges/2018"
TRAIN_NAME = "ISIC2018_Task3_Training"
TEST_NAME = "ISIC2018_Task3_Test"
CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
SEED = 42
VAL_FOLDS = 7  # one fold of seven is used for validation, about 14%


def fetch(filename, raw_dir):
    """Download one file and unpack it if it is a zip. Skips finished work."""
    target = raw_dir / filename
    if not target.exists():
        print("Downloading", filename)
        partial = raw_dir / (filename + ".part")
        with urllib.request.urlopen(f"{BASE_URL}/{filename}") as response:
            with open(partial, "wb") as out:
                shutil.copyfileobj(response, out)
        partial.rename(target)
    if target.suffix == ".zip" and not (raw_dir / target.stem).exists():
        with zipfile.ZipFile(target) as archive:
            archive.extractall(raw_dir)


def read_labels(raw_dir, name):
    """Return {image id: class name} from the one-hot ground truth file."""
    path = raw_dir / f"{name}_GroundTruth" / f"{name}_GroundTruth.csv"
    labels = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            labels[row["image"]] = max(CLASSES, key=lambda c: float(row[c]))
    return labels


def read_lesion_ids(raw_dir):
    with open(raw_dir / f"{TRAIN_NAME}_LesionGroupings.csv", newline="") as f:
        return {row["image"]: row["lesion_id"] for row in csv.DictReader(f)}


def split_by_lesion(labels, lesion_ids):
    """Split image ids into train and validation without sharing a lesion."""
    images = sorted(labels)
    y = [labels[i] for i in images]
    groups = [lesion_ids[i] for i in images]
    folds = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(folds.split(images, y, groups))
    shared = {groups[i] for i in train_idx} & {groups[i] for i in val_idx}
    if shared:
        raise RuntimeError(f"{len(shared)} lesions are in both train and validation")
    return [images[i] for i in train_idx], [images[i] for i in val_idx]


def save_images(images, labels, source_dir, target_dir, size):
    """Center-crop each image to a square, resize it and save it by class."""
    for name in CLASSES:
        (target_dir / name).mkdir(parents=True, exist_ok=True)

    def convert(image_id):
        with Image.open(source_dir / f"{image_id}.jpg") as img:
            small = ImageOps.fit(img.convert("RGB"), (size, size), Image.Resampling.LANCZOS)
        small.save(target_dir / labels[image_id] / f"{image_id}.png")

    with ThreadPoolExecutor() as pool:
        list(pool.map(convert, images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--size", type=int, default=112, help="image side in pixels")
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in (TRAIN_NAME, TEST_NAME):
        fetch(f"{name}_Input.zip", raw_dir)
        fetch(f"{name}_GroundTruth.zip", raw_dir)
    fetch(f"{TRAIN_NAME}_LesionGroupings.csv", raw_dir)

    labels = read_labels(raw_dir, TRAIN_NAME)
    test_labels = read_labels(raw_dir, TEST_NAME)
    train, val = split_by_lesion(labels, read_lesion_ids(raw_dir))

    splits = [
        ("train", train, labels, TRAIN_NAME),
        ("val", val, labels, TRAIN_NAME),
        ("test", sorted(test_labels), test_labels, TEST_NAME),
    ]
    for split, images, split_labels, name in splits:
        target = args.data_dir / split
        if target.exists():
            shutil.rmtree(target)
        save_images(images, split_labels, raw_dir / f"{name}_Input", target, args.size)
        counts = {c: sum(split_labels[i] == c for i in images) for c in CLASSES}
        print(f"{split}: {len(images)} images {counts}")


if __name__ == "__main__":
    main()
