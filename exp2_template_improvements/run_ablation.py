"""EXPERIMENT 2 - run the cumulative ablation and score every step on every test scheme.

    python exp2_template_improvements/run_ablation.py data/schemas/schema1.png data/schemas/schema2.png data/schemas/schema3.png

Step 0 = the experiment-1 baseline, step N = baseline + the first N improvements of STEP_NAMES.
For every scheme the ground truth data/ground_truth/<scheme name>.txt is used. Result rows
(experiment names exp2_step0_baseline, exp2_step1_multi_scale, ...) are appended to results/results.csv
and an annotated image + txt per step is saved in results/. A summary table is printed at the end.
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.boxes_io import read_boxes  # noqa: E402
from common.evaluation import evaluate  # noqa: E402
from common.runner import REPO_ROOT, default_truth_path, load_symbol_templates, save_and_score  # noqa: E402
from exp2_template_improvements.template_matching_steps import STEP_NAMES, detect_with_steps  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Cumulative ablation of the template matching steps")
    parser.add_argument("images", nargs="+", help="test schemes (each needs data/ground_truth/<name>.txt)")
    parser.add_argument("--symbols", default=os.path.join(REPO_ROOT, "data", "symbols_set1"))
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results"))
    parser.add_argument("--csv", default=os.path.join(REPO_ROOT, "results", "results.csv"))
    parser.add_argument("--truth", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    templates = load_symbol_templates(args.symbols)
    summary = []
    for step_count in range(len(STEP_NAMES) + 1):
        enabled = set(STEP_NAMES[:step_count])
        step_label = "baseline" if step_count == 0 else STEP_NAMES[step_count - 1]
        experiment = f"exp2_step{step_count}_{step_label}"
        for image_path in args.images:
            print(f"\n=== {experiment} on {os.path.basename(image_path)} ===")
            image = cv2.imread(image_path)
            if image is None:
                raise SystemExit(f"Cannot read image: {image_path}")
            start = time.perf_counter()
            detections = detect_with_steps(image, templates, enabled)
            seconds = time.perf_counter() - start
            save_and_score(image_path, image, detections, experiment, seconds, args)
            truth_path = default_truth_path(image_path)
            if os.path.isfile(truth_path):
                totals = evaluate(detections, read_boxes(truth_path), args.iou_threshold)["ALL"]
                summary.append((experiment, os.path.basename(image_path), totals))

    print("\n=== SUMMARY (all labels) ===")
    print(f'{"experiment":<34}{"scheme":<16}{"TP":>4}{"FP":>6}{"FN":>4}{"prec":>7}{"rec":>6}{"F1":>6}')
    for experiment, scheme, totals in summary:
        print(f'{experiment:<34}{scheme:<16}{totals["tp"]:>4}{totals["fp"]:>6}{totals["fn"]:>4}'
              f'{totals["precision"]:>7.2f}{totals["recall"]:>6.2f}{totals["f1"]:>6.2f}')


if __name__ == "__main__":
    main()
