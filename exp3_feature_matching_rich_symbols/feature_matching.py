"""EXPERIMENT 3 - feature matching on a symbol set that is rich in features.

Same SIFT idea as experiment 1, in two modes so the effect of each improvement is measurable:

  --mode single   exactly the experiment-1 baseline: Lowe ratio test + homography, ONE box per symbol type
  --mode multi    finds EVERY instance of a symbol:
                    * instead of Lowe's ratio test, all candidates within DISTANCE_TOLERANCE of the best
                      match are kept (Lowe's test throws away symbols that occur several times, because
                      their best and second best match are equally good)
                    * RANSAC finds the largest consistent group (scale + rotation + translation)
                    * those scheme keypoints are removed and the search repeats (max MAX_INSTANCES)

Usage (symbol set with many features in data/symbols_set2_rich):
    python exp3_feature_matching_rich_symbols/feature_matching.py data/schemas/schema_rich1.png \
        --symbols data/symbols_set2_rich --experiment exp3_feature_multi --mode multi
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.geometry import non_maximum_suppression  # noqa: E402
from common.runner import REPO_ROOT, load_symbol_templates, run_detector  # noqa: E402

RATIO = 0.75               # single mode: Lowe's ratio
MIN_MATCHES = 10           # minimum good matches (single) / RANSAC inliers (multi)
CANDIDATES = 4             # multi mode: candidate matches per symbol keypoint
DISTANCE_TOLERANCE = 0.30  # multi mode: keep candidates up to 30% worse than the best one
MAX_INSTANCES = 50         # multi mode: per symbol type
SCALE_RANGE = (0.1, 4.0)   # multi mode: plausible size of a symbol in the scheme relative to its crop
RANSAC_THRESHOLD = 5.0     # pixels


def add_arguments(parser):
    parser.add_argument("--mode", choices=["single", "multi"], default="multi")
    parser.add_argument("--ratio", type=float, default=RATIO)
    parser.add_argument("--min-matches", type=int, default=MIN_MATCHES)
    parser.set_defaults(symbols=os.path.join(REPO_ROOT, "data", "symbols_set2_rich"))


def outline_box(template_shape, transform_function):
    height, width = template_shape
    outline = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
    return cv2.boundingRect(transform_function(outline).astype(np.int32))


def match_single(matcher, template_keypoints, template_descriptors, scheme_keypoints,
                 scheme_descriptors, template_shape, args):
    good_matches = [pair[0] for pair in matcher.knnMatch(template_descriptors, scheme_descriptors, k=2)
                    if len(pair) == 2 and pair[0].distance < args.ratio * pair[1].distance]
    print(f"    {len(good_matches)} good matches (ratio {args.ratio})")
    if len(good_matches) < args.min_matches:
        return []
    source = np.float32([template_keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    target = np.float32([scheme_keypoints[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    homography, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, RANSAC_THRESHOLD)
    if homography is None or int(inlier_mask.sum()) < args.min_matches:
        return []
    box = outline_box(template_shape, lambda points: cv2.perspectiveTransform(points, homography))
    return [(box, float(inlier_mask.sum()) / len(good_matches))]


def match_multi(matcher, template_keypoints, template_descriptors, scheme_keypoints,
                scheme_descriptors, template_shape, args):
    available = np.ones(len(scheme_keypoints), dtype=bool)
    instances = []
    for _ in range(MAX_INSTANCES):
        available_indices = np.flatnonzero(available)
        if len(available_indices) < args.min_matches:
            break
        candidate_lists = matcher.knnMatch(template_descriptors, scheme_descriptors[available_indices],
                                           k=min(CANDIDATES, len(available_indices)))
        source_points, target_points, scheme_indices = [], [], []
        for candidates in candidate_lists:
            for match in candidates:
                if match.distance <= candidates[0].distance * (1 + DISTANCE_TOLERANCE):
                    scheme_index = available_indices[match.trainIdx]
                    source_points.append(template_keypoints[match.queryIdx].pt)
                    target_points.append(scheme_keypoints[scheme_index].pt)
                    scheme_indices.append(scheme_index)
        if len(source_points) < args.min_matches:
            break
        transform, inlier_mask = cv2.estimateAffinePartial2D(
            np.float32(source_points), np.float32(target_points),
            method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THRESHOLD)
        if transform is None or int(inlier_mask.sum()) < args.min_matches:
            break
        used = np.array(scheme_indices)[inlier_mask.ravel() == 1]
        available[used] = False                                # do not reuse these keypoints
        scale = float(np.hypot(transform[0, 0], transform[1, 0]))
        if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
            continue
        box = outline_box(template_shape, lambda points: cv2.transform(points, transform))
        instances.append((box, min(1.0, float(inlier_mask.sum()) / len(template_keypoints))))
    print(f"    {len(instances)} instance(s)")
    return instances


def detect(image, args):
    sift = cv2.SIFT_create()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    scheme_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scheme_keypoints, scheme_descriptors = sift.detectAndCompute(scheme_gray, None)
    print(f"[info] scheme: {len(scheme_keypoints)} keypoints")
    if scheme_descriptors is None:
        return []
    match_function = match_multi if args.mode == "multi" else match_single

    detections = []
    for label, template_gray in load_symbol_templates(args.symbols):
        template_keypoints, template_descriptors = sift.detectAndCompute(template_gray, None)
        print(f"[info] {label}: {len(template_keypoints)} keypoints in the symbol")
        if template_descriptors is None or len(template_keypoints) < max(2, args.min_matches):
            print("    too few keypoints, skipped")
            continue
        for box, score in match_function(matcher, template_keypoints, template_descriptors,
                                         scheme_keypoints, scheme_descriptors, template_gray.shape, args):
            detections.append({"label": label, "score": score, "box": box})
    return non_maximum_suppression(detections, 0.3) if args.mode == "multi" else detections


if __name__ == "__main__":
    run_detector(detect, "Experiment 3: feature matching (SIFT) on feature-rich symbols", add_arguments)
