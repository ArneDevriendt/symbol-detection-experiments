"""EXPERIMENT 1 - template matching, the simplest possible version (baseline).

What it does: slide every symbol crop over the scheme at its ORIGINAL size (scale 1.0), in grayscale,
and report every position whose correlation score is >= THRESHOLD.

What it deliberately does NOT do (these are added step by step in experiment 2):
  - no multi-scale search          - no inverting / blurring
  - no removal of overlapping boxes - no per-label thresholds - no detect-and-erase

Usage:
    python exp1_baseline/template_matching.py data/schemas/schema1.png --experiment exp1_template
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.runner import load_symbol_templates, run_detector  # noqa: E402

THRESHOLD = 0.6


def add_arguments(parser):
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help="minimum correlation score (0-1)")


def detect(image, args):
    scheme_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detections = []
    for label, template_gray in load_symbol_templates(args.symbols):
        template_height, template_width = template_gray.shape
        if template_height > scheme_gray.shape[0] or template_width > scheme_gray.shape[1]:
            print(f"[info] {label}: template larger than the scheme, skipped")
            continue
        match_scores = cv2.matchTemplate(scheme_gray, template_gray, cv2.TM_CCOEFF_NORMED)
        print(f"[info] {label}: best score {match_scores.max():.2f}")
        rows, columns = np.where(match_scores >= args.threshold)
        for row, column in zip(rows, columns):
            detections.append({"label": label, "score": float(match_scores[row, column]),
                               "box": (int(column), int(row), template_width, template_height)})
    return detections


if __name__ == "__main__":
    run_detector(detect, "Experiment 1: simplest template matching", add_arguments)
