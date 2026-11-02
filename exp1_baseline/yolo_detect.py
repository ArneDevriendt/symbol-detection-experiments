"""EXPERIMENT 1 - YOLOv8 detection with trained weights (plain model output, no extra post-processing).

    python exp1_baseline/yolo_detect.py data/schemas/schema1.png --experiment exp1_yolo_cpu --weights runs/yolo_cpu/weights/best.pt
    python exp1_baseline/yolo_detect.py data/schemas/schema1.png --experiment exp1_yolo_gpu --weights runs/yolo_gpu/weights/best.pt

--imgsz must be the value used for training.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.runner import REPO_ROOT, run_detector  # noqa: E402


def add_arguments(parser):
    parser.add_argument("--weights", default=os.path.join(REPO_ROOT, "runs", "yolo_gpu", "weights", "best.pt"))
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default="cpu")


def detect(image, args):
    from ultralytics import YOLO
    if not os.path.isfile(args.weights):
        raise SystemExit(f"Weights not found: {args.weights} (train first, see exp1_baseline/yolo_train.py)")
    model = YOLO(args.weights)
    device = args.device if args.device == "cpu" else int(args.device)
    result = model.predict(image, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)[0]
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0])
        detections.append({"label": result.names[int(box.cls[0])], "score": float(box.conf[0]),
                           "box": (int(x1), int(y1), int(x2 - x1), int(y2 - y1))})
    return detections


if __name__ == "__main__":
    run_detector(detect, "Experiment 1: YOLOv8 detection", add_arguments)
