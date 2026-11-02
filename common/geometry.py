"""Box geometry. A box is always a tuple (x, y, width, height) in pixels, (x, y) = top-left corner."""


def overlap_area(box_a, box_b):
    """Area in pixels of the intersection of two boxes (0 if they do not touch)."""
    x_a, y_a, width_a, height_a = box_a
    x_b, y_b, width_b, height_b = box_b
    overlap_width = max(0, min(x_a + width_a, x_b + width_b) - max(x_a, x_b))
    overlap_height = max(0, min(y_a + height_a, y_b + height_b) - max(y_a, y_b))
    return overlap_width * overlap_height


def intersection_over_union(box_a, box_b):
    """IoU = intersection area / union area, between 0 (no overlap) and 1 (identical boxes)."""
    intersection = overlap_area(box_a, box_b)
    union = box_a[2] * box_a[3] + box_b[2] * box_b[3] - intersection
    return intersection / union if union > 0 else 0.0


def non_maximum_suppression(detections, iou_threshold=0.3):
    """Keep the best-scoring box of every group of overlapping boxes.

    Detections are dicts: {"label": str, "score": float, "box": (x, y, w, h)}.
    Boxes of different labels also suppress each other (one symbol = one label).
    """
    by_score = sorted(detections, key=lambda detection: detection["score"], reverse=True)
    kept = []
    for candidate in by_score:
        is_duplicate = any(
            intersection_over_union(candidate["box"], accepted["box"]) > iou_threshold
            for accepted in kept
        )
        if not is_duplicate:
            kept.append(candidate)
    return kept


def remove_contained(detections, min_contained_fraction=0.8, min_score_ratio=0.85):
    """Drop a box that lies for >= `min_contained_fraction` inside a larger box whose score is
    at least `min_score_ratio` x its own score. Removes fragments of a bigger symbol."""
    kept = []
    for candidate in detections:
        _, _, width, height = candidate["box"]
        is_fragment = False
        for other in detections:
            if other is candidate:
                continue
            if other["box"][2] * other["box"][3] <= width * height:
                continue
            if other["score"] < min_score_ratio * candidate["score"]:
                continue
            if overlap_area(candidate["box"], other["box"]) >= min_contained_fraction * width * height:
                is_fragment = True
                break
        if not is_fragment:
            kept.append(candidate)
    return kept
