"""Reading and writing boxes in the simple text format used everywhere in this project.

One box per line, separated by spaces or tabs:

    label x y width height [score]

Ground-truth files have no score. Labels cannot contain spaces. Lines starting with # are ignored.
This is also the TXT format that tools/annotate.py writes.
"""
import os


def read_boxes(path):
    """Return a list of {"label", "box": (x, y, w, h), "score"} (score = 1.0 if absent)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    boxes = []
    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                raise ValueError(f"{path}, line {line_number}: expected 'label x y w h [score]'")
            x, y, width, height = (int(float(value)) for value in parts[1:5])
            score = float(parts[5]) if len(parts) > 5 else 1.0
            boxes.append({"label": parts[0], "box": (x, y, width, height), "score": score})
    return boxes


def write_boxes(path, detections):
    with open(path, "w", encoding="utf-8") as file:
        for detection in detections:
            x, y, width, height = (int(value) for value in detection["box"])
            file.write(f'{detection["label"]}\t{x}\t{y}\t{width}\t{height}\t{detection["score"]:.4f}\n')
