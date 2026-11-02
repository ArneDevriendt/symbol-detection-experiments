"""EXPERIMENT 2 - template matching improved STEP BY STEP (ablation).

Starting point = the experiment-1 baseline. Every step below can be switched on and is cumulative in the
ablation (run_ablation.py): step 1 = baseline + multi_scale, step 2 = step 1 + preprocess, ...

    STEPS (in order)     what it changes                                               why
    1 multi_scale        search 37 sizes (0.15x - 2.4x) instead of 1.0x only             crops are bigger than the symbols in the scheme
    2 preprocess         invert (lines become white) + Gaussian blur on scheme AND crop  tolerates small line-thickness/anti-aliasing differences
    3 nms                keep only the best box of overlapping boxes (IoU > 0.3)         one symbol produces hundreds of neighbouring hits
    4 remove_contained   drop boxes that sit inside a bigger box with a similar score    fragments of a big symbol look like small symbols
    5 label_thresholds   own minimum score per label (LABEL_THRESHOLDS)                  simple shapes need a stricter threshold
    6 erase_rounds       paint found symbols white and search again (max 6 rounds)       a found symbol cannot be reported twice, hidden ones appear

Single run with chosen steps:
    python exp2_template_improvements/template_matching_steps.py data/schemas/schema1.png \
        --experiment exp2_manual --enable multi_scale,preprocess,nms
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.geometry import non_maximum_suppression, remove_contained  # noqa: E402
from common.runner import load_symbol_templates, run_detector  # noqa: E402

STEP_NAMES = ["multi_scale", "preprocess", "nms", "remove_contained", "label_thresholds", "erase_rounds"]

THRESHOLD = 0.6                                              # same as experiment 1
LABEL_THRESHOLDS = {"Klep": 0.80, "Silo": 0.75, "Ketting": 0.75}   # step 5; tuned on schema 1 (see docs)
SINGLE_SCALE = [1.0]
MANY_SCALES = [0.15 * 1.08 ** index for index in range(37)]  # step 1
BLUR_SIZE = 5                                                # step 2 (odd number)
NMS_IOU = 0.3                                                # step 3
MAX_ROUNDS = 6                                               # step 6
ERASE_PADDING = 2                                            # step 6: extra pixels erased around a box


def preprocess(gray):
    """White background / black lines -> soft white lines on black."""
    return cv2.GaussianBlur(255 - gray, (BLUR_SIZE, BLUR_SIZE), 0)


def find_candidates(scheme_gray, templates, enabled):
    """One search pass over all templates and scales -> list of candidate detections."""
    scales = MANY_SCALES if "multi_scale" in enabled else SINGLE_SCALE
    scheme = preprocess(scheme_gray) if "preprocess" in enabled else scheme_gray
    candidates = []
    for label, template_gray in templates:
        threshold = LABEL_THRESHOLDS.get(label, THRESHOLD) if "label_thresholds" in enabled else THRESHOLD
        for scale in scales:
            scaled = cv2.resize(template_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            height, width = scaled.shape
            if height < 10 or width < 10 or height > scheme.shape[0] or width > scheme.shape[1]:
                continue
            template = preprocess(scaled) if "preprocess" in enabled else scaled
            if template.std() < 1e-3:                        # empty template: correlation undefined
                continue
            match_scores = cv2.matchTemplate(scheme, template, cv2.TM_CCOEFF_NORMED)
            rows, columns = np.where(match_scores >= threshold)
            candidates += [{"label": label, "score": float(match_scores[row, column]),
                            "box": (int(column), int(row), width, height)}
                           for row, column in zip(rows, columns)]
    if "remove_contained" in enabled:
        candidates = remove_contained(candidates)
    if "nms" in enabled:
        candidates = non_maximum_suppression(candidates, NMS_IOU)
    return candidates


def detect_with_steps(image, templates, enabled):
    working_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rounds = MAX_ROUNDS if "erase_rounds" in enabled else 1
    all_detections = []
    for round_index in range(rounds):
        new_detections = find_candidates(working_gray, templates, enabled)
        if not new_detections:
            break
        all_detections += new_detections
        for detection in new_detections:                     # paint what was found white
            x, y, width, height = detection["box"]
            top, left = max(0, y - ERASE_PADDING), max(0, x - ERASE_PADDING)
            working_gray[top:y + height + ERASE_PADDING, left:x + width + ERASE_PADDING] = 255
        if rounds > 1:
            print(f"[info] round {round_index + 1}: {len(new_detections)} found")
    return all_detections


def add_arguments(parser):
    parser.add_argument("--enable", default="",
                        help=f"comma separated steps to switch on: {','.join(STEP_NAMES)}")


def detect(image, args):
    enabled = {name for name in args.enable.split(",") if name}
    unknown = enabled - set(STEP_NAMES)
    if unknown:
        raise SystemExit(f"Unknown step(s): {sorted(unknown)}. Choose from {STEP_NAMES}")
    return detect_with_steps(image, load_symbol_templates(args.symbols), enabled)


if __name__ == "__main__":
    run_detector(detect, "Experiment 2: template matching with selectable improvement steps", add_arguments)
