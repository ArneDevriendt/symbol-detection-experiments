"""Build a YOLO dataset folder with a reproducible train/val split.

Input : a folder with training images and a folder with YOLO label files (same file name, .txt) and a
        classes.txt (one class name per line, line number = class id).
Output: data/yolo_dataset/{images,labels}/{train,val}/ and data/yolo_dataset/data.yaml

    python tools/prepare_yolo_dataset.py --images my_images --labels my_labels --classes classes.txt

The split depends only on --seed, so the CPU run and the GPU run of experiment 1 use the SAME split.
IMPORTANT: put only TRAINING images here. The test schemes of the experiments (data/schemas/) must never
be part of the training data.
"""
import argparse
import os
import random
import shutil

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def main():
    parser = argparse.ArgumentParser(description="Create the YOLO dataset with a seeded train/val split")
    parser.add_argument("--images", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--classes", required=True)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "yolo_dataset"))
    args = parser.parse_args()

    with open(args.classes, encoding="utf-8") as file:
        class_names = [line.strip() for line in file if line.strip()]

    image_files = sorted(name for name in os.listdir(args.images) if name.lower().endswith(IMAGE_EXTENSIONS))
    pairs = []
    for image_file in image_files:
        label_file = os.path.splitext(image_file)[0] + ".txt"
        if os.path.isfile(os.path.join(args.labels, label_file)):
            pairs.append((image_file, label_file))
        else:
            print(f"[warning] no label file for {image_file}, skipped")
    if not pairs:
        raise SystemExit("No image/label pairs found.")

    random.Random(args.seed).shuffle(pairs)
    val_count = max(1, round(len(pairs) * args.val_fraction))
    splits = {"val": pairs[:val_count], "train": pairs[val_count:]}

    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    for split, split_pairs in splits.items():
        os.makedirs(os.path.join(args.out, "images", split))
        os.makedirs(os.path.join(args.out, "labels", split))
        for image_file, label_file in split_pairs:
            shutil.copy(os.path.join(args.images, image_file), os.path.join(args.out, "images", split, image_file))
            shutil.copy(os.path.join(args.labels, label_file), os.path.join(args.out, "labels", split, label_file))

    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as file:
        file.write(f"path: {os.path.abspath(args.out).replace(os.sep, '/')}\n")
        file.write("train: images/train\nval: images/val\nnames:\n")
        for index, name in enumerate(class_names):
            file.write(f"  {index}: {name}\n")
    print(f"{len(splits['train'])} train / {len(splits['val'])} val images -> {args.out}")


if __name__ == "__main__":
    main()
