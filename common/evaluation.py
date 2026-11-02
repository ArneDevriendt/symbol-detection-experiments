"""Scoring detections against a ground truth (hand-made boxes).

A detection is a TRUE POSITIVE (TP) if
  * it has the same label as a ground-truth box,
  * IoU(detection, ground-truth box) >= iou_threshold (default 0.5), and
  * that ground-truth box was not already matched by a better-scoring detection.
Every other detection is a FALSE POSITIVE (FP); every unmatched ground-truth box is a FALSE NEGATIVE (FN).

    precision = TP / (TP + FP)     "of everything reported, how much is right?"
    recall    = TP / (TP + FN)     "of everything that is there, how much was found?"
    F1        = 2PR / (P + R)      harmonic mean of both

Command line (score a saved result file):
    python -m common.evaluation --pred results/x.txt --truth data/ground_truth/schema1.txt
"""
import argparse
import csv
import os

from common.boxes_io import read_boxes
from common.geometry import intersection_over_union

CSV_COLUMNS = ["experiment", "schema", "label", "tp", "fp", "fn", "precision", "recall", "f1", "seconds"]


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def evaluate(detections, ground_truth, iou_threshold=0.5):
    """Return {label: {"tp", "fp", "fn", "precision", "recall", "f1"}, ..., "ALL": {...}}."""
    labels = sorted({d["label"] for d in detections} | {g["label"] for g in ground_truth})
    counts = {label: {"tp": 0, "fp": 0, "fn": 0} for label in labels}
    for label in labels:
        label_detections = sorted((d for d in detections if d["label"] == label),
                                  key=lambda d: d["score"], reverse=True)
        label_truth = [g for g in ground_truth if g["label"] == label]
        matched = set()
        for detection in label_detections:
            best_index, best_iou = None, iou_threshold
            for index, truth in enumerate(label_truth):
                if index in matched:
                    continue
                iou = intersection_over_union(detection["box"], truth["box"])
                if iou >= best_iou:
                    best_index, best_iou = index, iou
            if best_index is None:
                counts[label]["fp"] += 1
            else:
                matched.add(best_index)
                counts[label]["tp"] += 1
        counts[label]["fn"] = len(label_truth) - len(matched)

    counts["ALL"] = {key: sum(counts[label][key] for label in labels) for key in ("tp", "fp", "fn")}
    for values in counts.values():
        values["precision"] = safe_divide(values["tp"], values["tp"] + values["fp"])
        values["recall"] = safe_divide(values["tp"], values["tp"] + values["fn"])
        values["f1"] = safe_divide(2 * values["precision"] * values["recall"],
                                   values["precision"] + values["recall"])
    return counts


def print_report(counts):
    print(f'{"label":<14}{"TP":>5}{"FP":>5}{"FN":>5}{"precision":>11}{"recall":>9}{"F1":>7}')
    for label, values in counts.items():
        print(f'{label:<14}{values["tp"]:>5}{values["fp"]:>5}{values["fn"]:>5}'
              f'{values["precision"]:>11.2f}{values["recall"]:>9.2f}{values["f1"]:>7.2f}')


def append_to_csv(csv_path, experiment, schema, counts, seconds=None):
    """Add one row per label (plus ALL) to the results table, creating it if needed."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    is_new_file = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        if is_new_file:
            writer.writeheader()
        for label, values in counts.items():
            writer.writerow({
                "experiment": experiment, "schema": schema, "label": label,
                "tp": values["tp"], "fp": values["fp"], "fn": values["fn"],
                "precision": f'{values["precision"]:.4f}', "recall": f'{values["recall"]:.4f}',
                "f1": f'{values["f1"]:.4f}', "seconds": "" if seconds is None else f"{seconds:.2f}",
            })


def main():
    parser = argparse.ArgumentParser(description="Score a detection file against a ground truth")
    parser.add_argument("--pred", required=True, help="detections txt (label x y w h score)")
    parser.add_argument("--truth", required=True, help="ground truth txt (label x y w h)")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()
    print_report(evaluate(read_boxes(args.pred), read_boxes(args.truth), args.iou_threshold))


if __name__ == "__main__":
    main()
