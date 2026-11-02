"""Convert a ground-truth txt (label x y w h in pixels, made with tools/annotate.py) into a YOLO label file.

    python tools/txt_to_yolo.py data/schemas/schema2.png data/ground_truth/schema2.txt --classes classes.txt --out my_labels

YOLO format per line: class_id x_center y_center width height, all divided by the image size (0-1).
Use this to turn extra annotated TRAINING schemes into YOLO training data (not the test schemes!).
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.boxes_io import read_boxes  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Pixel txt -> YOLO label file")
    parser.add_argument("image")
    parser.add_argument("truth", help="txt with label x y w h")
    parser.add_argument("--classes", required=True, help="classes.txt, one name per line")
    parser.add_argument("--out", required=True, help="output folder for the YOLO label file")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    image_height, image_width = image.shape[:2]
    with open(args.classes, encoding="utf-8") as file:
        class_ids = {line.strip(): index for index, line in enumerate(file) if line.strip()}

    os.makedirs(args.out, exist_ok=True)
    output_path = os.path.join(args.out, os.path.splitext(os.path.basename(args.image))[0] + ".txt")
    with open(output_path, "w", encoding="utf-8") as file:
        for item in read_boxes(args.truth):
            if item["label"] not in class_ids:
                raise SystemExit(f'Label "{item["label"]}" is not in {args.classes}')
            x, y, width, height = item["box"]
            file.write(f'{class_ids[item["label"]]} {(x + width / 2) / image_width:.6f} '
                       f'{(y + height / 2) / image_height:.6f} {width / image_width:.6f} {height / image_height:.6f}\n')
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
