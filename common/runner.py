"""Shared command line for every detector, so all methods are run and scored in exactly the same way.

A detector is a function:   detect(image_bgr, args) -> list of {"label", "score", "box": (x, y, w, h)}

Usage of any detector script:
    python <script>.py data/schemas/schema1.png --experiment exp1_template
Optional:
    --symbols DIR      folder with the symbol crops (default data/symbols_set1)
    --truth FILE       ground-truth txt -> scores are computed and appended to results/results.csv
                       (default: data/ground_truth/<image name>.txt if that file exists)
    --out-dir DIR      where the annotated image and detections txt are saved (default results)
    --show             open the annotated result in a window
"""
import argparse
import os
import time

import cv2

from common.boxes_io import read_boxes, write_boxes
from common.drawing import draw_detections
from common.evaluation import append_to_csv, evaluate, print_report

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def default_truth_path(image_path):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(REPO_ROOT, "data", "ground_truth", stem + ".txt")


def build_parser(description, add_extra_arguments=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("image", help="picture of the scheme")
    parser.add_argument("--experiment", required=True,
                        help="name used for the output files and in results.csv, e.g. exp1_template")
    parser.add_argument("--symbols", default=os.path.join(REPO_ROOT, "data", "symbols_set1"))
    parser.add_argument("--truth", default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results"))
    parser.add_argument("--csv", default=os.path.join(REPO_ROOT, "results", "results.csv"))
    parser.add_argument("--show", action="store_true")
    if add_extra_arguments:
        add_extra_arguments(parser)
    return parser


def load_symbol_templates(symbols_dir):
    """Return [(label, grayscale_image)]. 'Klep_2.png' -> label 'Klep' (several crops per symbol)."""
    import re
    if not os.path.isdir(symbols_dir):
        raise SystemExit(f"Symbols folder not found: {symbols_dir}")
    templates = []
    for filename in sorted(os.listdir(symbols_dir)):
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            gray = cv2.imread(os.path.join(symbols_dir, filename), cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                label = re.sub(r"[_-]?\d+$", "", os.path.splitext(filename)[0])
                templates.append((label, gray))
    if not templates:
        raise SystemExit(f"No symbol images in {symbols_dir}")
    return templates


def save_and_score(image_path, image, detections, experiment, seconds, args):
    """Write annotated image + txt, print the report and append it to the results table."""
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    base = os.path.join(args.out_dir, f"{experiment}__{stem}")
    cv2.imwrite(base + ".png", draw_detections(image, detections))
    write_boxes(base + ".txt", detections)
    print(f"{len(detections)} detection(s) in {seconds:.1f}s -> {base}.png / .txt")

    truth_path = args.truth or default_truth_path(image_path)
    if os.path.isfile(truth_path):
        counts = evaluate(detections, read_boxes(truth_path), args.iou_threshold)
        print_report(counts)
        append_to_csv(args.csv, experiment, stem, counts, seconds)
        print(f"scores appended to {args.csv}")
    else:
        print(f"(no ground truth at {truth_path}: not scored)")
    return base


def run_detector(detect, description, add_extra_arguments=None):
    args = build_parser(description, add_extra_arguments).parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    start = time.perf_counter()
    detections = detect(image, args)
    seconds = time.perf_counter() - start
    base = save_and_score(args.image, image, detections, args.experiment, seconds, args)
    if args.show:
        cv2.imshow(args.experiment, cv2.imread(base + ".png"))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
