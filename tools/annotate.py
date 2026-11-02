"""Local annotation tool: draw the GROUND-TRUTH boxes of a scheme by hand.

    python tools/annotate.py data/schemas/schema2.png
    python tools/annotate.py data/schemas/schema1.png --load data/ground_truth/schema1.draft.txt

The result is saved as data/ground_truth/<scheme name>.txt (label x y w h per line), which is exactly what the
evaluation expects. If that file already exists it is loaded, so you can stop and continue later.

Controls (image window):
    A            add a box: click two opposite corners, then type the label in the terminal
    left click   select a box (smallest first; click again at the same spot = next overlapping box)
    D            delete the selected box
    S            save
    Q / Escape   quit (asks nothing: press S first!)
Boxes have one fixed colour per label.
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.boxes_io import read_boxes, write_boxes  # noqa: E402
from common.drawing import color_for_label  # noqa: E402
from common.runner import REPO_ROOT  # noqa: E402

WINDOW = "annotate"


def pick_box(boxes, x, y, currently_selected):
    """Index of the box under (x, y); repeated clicks cycle through overlapping boxes (smallest first)."""
    candidates = [index for index, item in enumerate(boxes)
                  if item["box"][0] <= x <= item["box"][0] + item["box"][2]
                  and item["box"][1] <= y <= item["box"][1] + item["box"][3]]
    candidates.sort(key=lambda index: boxes[index]["box"][2] * boxes[index]["box"][3])
    if not candidates:
        return None
    if currently_selected in candidates:
        return candidates[(candidates.index(currently_selected) + 1) % len(candidates)]
    return candidates[0]


def render(image, boxes, selected, corner_points):
    canvas = image.copy()
    for index, item in enumerate(boxes):
        x, y, width, height = item["box"]
        color = color_for_label(item["label"])
        thickness = 4 if index == selected else 2
        cv2.rectangle(canvas, (x, y), (x + width, y + height), color, thickness)
        cv2.putText(canvas, f'{index + 1}:{item["label"]}', (x, max(14, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for point in corner_points:
        cv2.circle(canvas, point, 5, (0, 0, 255), -1)
    cv2.putText(canvas, "A add | click select | D delete | S save | Q quit", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Draw ground-truth boxes by hand")
    parser.add_argument("image")
    parser.add_argument("--load", default=None, help="start from this txt instead of the existing ground truth")
    parser.add_argument("--out", default=None, help="output txt (default data/ground_truth/<name>.txt)")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    stem = os.path.splitext(os.path.basename(args.image))[0]
    output_path = args.out or os.path.join(REPO_ROOT, "data", "ground_truth", stem + ".txt")
    start_path = args.load or output_path
    boxes = read_boxes(start_path) if os.path.isfile(start_path) else []
    state = {"adding": False, "corners": [], "selected": None}
    print(f"Loaded {len(boxes)} box(es) from {start_path}" if boxes else "Starting with an empty annotation.")

    def refresh():
        cv2.imshow(WINDOW, render(image, boxes, state["selected"], state["corners"]))

    def on_mouse(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if state["adding"]:
            state["corners"].append((x, y))
            if len(state["corners"]) == 2:
                label = input("Label for the new box (empty = cancel): ").strip().replace(" ", "_")
                if label:
                    (x1, y1), (x2, y2) = state["corners"]
                    boxes.append({"label": label, "score": 1.0,
                                  "box": (min(x1, x2), min(y1, y2), max(1, abs(x2 - x1)), max(1, abs(y2 - y1)))})
                state["adding"], state["corners"] = False, []
        else:
            state["selected"] = pick_box(boxes, x, y, state["selected"])
        refresh()

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    refresh()
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("a"):
            state.update(adding=True, corners=[], selected=None)
            print("Add mode: click two opposite corners.")
            refresh()
        elif key == ord("d") and state["selected"] is not None:
            removed = boxes.pop(state["selected"])
            print(f'Removed {removed["label"]} {removed["box"]}')
            state["selected"] = None
            refresh()
        elif key == ord("s"):
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            write_boxes(output_path, [{**item, "score": 1.0} for item in boxes])
            print(f"Saved {len(boxes)} box(es) -> {output_path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
