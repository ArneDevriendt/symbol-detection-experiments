"""EXPERIMENT 1 - feature matching, the simplest possible version (baseline).

Classic recipe (OpenCV tutorial):
  1. SIFT keypoints + descriptors for the symbol and the scheme (default SIFT settings).
  2. Match descriptors (brute force, k=2) and keep the good ones with Lowe's ratio test.
  3. If enough good matches: RANSAC homography -> project the symbol outline into the scheme.
  4. Result: AT MOST ONE box per symbol type.

Known limits that experiment 3 addresses: line drawings give few keypoints, Lowe's ratio test rejects
symbols that occur several times, and only one instance per symbol is searched.

Usage:
    python exp1_baseline/feature_matching.py data/schemas/schema1.png --experiment exp1_feature
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.runner import load_symbol_templates, run_detector  # noqa: E402

RATIO = 0.75         # Lowe's ratio test: best match must be clearly better than the second best
MIN_MATCHES = 10     # minimum number of good matches / RANSAC inliers


def add_arguments(parser):
    parser.add_argument("--ratio", type=float, default=RATIO)
    parser.add_argument("--min-matches", type=int, default=MIN_MATCHES)


def detect(image, args):
    sift = cv2.SIFT_create()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    scheme_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scheme_keypoints, scheme_descriptors = sift.detectAndCompute(scheme_gray, None)
    print(f"[info] scheme: {len(scheme_keypoints)} keypoints")

    detections = []
    for label, template_gray in load_symbol_templates(args.symbols):
        template_keypoints, template_descriptors = sift.detectAndCompute(template_gray, None)
        print(f"[info] {label}: {len(template_keypoints)} keypoints in the symbol")
        if template_descriptors is None or scheme_descriptors is None or len(template_keypoints) < 2:
            print(f"[info] {label}: not enough keypoints, skipped")
            continue

        good_matches = []
        for pair in matcher.knnMatch(template_descriptors, scheme_descriptors, k=2):
            if len(pair) == 2 and pair[0].distance < args.ratio * pair[1].distance:
                good_matches.append(pair[0])
        print(f"[info] {label}: {len(good_matches)} good matches")
        if len(good_matches) < args.min_matches:
            continue

        source_points = np.float32([template_keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        target_points = np.float32([scheme_keypoints[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        homography, inlier_mask = cv2.findHomography(source_points, target_points, cv2.RANSAC, 5.0)
        if homography is None or int(inlier_mask.sum()) < args.min_matches:
            continue

        height, width = template_gray.shape
        outline = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(outline, homography)
        x, y, box_width, box_height = cv2.boundingRect(projected.astype(np.int32))
        detections.append({"label": label, "score": float(inlier_mask.sum()) / len(good_matches),
                           "box": (x, y, box_width, box_height)})
    return detections


if __name__ == "__main__":
    run_detector(detect, "Experiment 1: simplest feature matching (SIFT + homography)", add_arguments)
