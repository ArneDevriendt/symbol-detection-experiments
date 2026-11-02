"""EXPERIMENT 1 - YOLOv8 training. Run it twice with the SAME settings, once per device:

    python exp1_baseline/yolo_train.py --device cpu --name yolo_cpu
    python exp1_baseline/yolo_train.py --device 0   --name yolo_gpu

Fairness: model, epochs, image size, batch, seed and dataset split are identical; only the device differs.
Prepare the dataset first with tools/prepare_yolo_dataset.py.
The wall-clock time and the validation metrics are appended to results/yolo_training.csv.
Weights end up in runs/<name>/weights/best.pt.
"""
import argparse
import csv
import os
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on the symbol dataset")
    parser.add_argument("--device", required=True, help="'cpu' or a GPU index such as 0")
    parser.add_argument("--name", required=True, help="run name, e.g. yolo_cpu / yolo_gpu")
    parser.add_argument("--data", default=os.path.join(REPO_ROOT, "data", "yolo_dataset", "data.yaml"))
    parser.add_argument("--model", default="yolov8n.pt", help="pretrained start weights")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from ultralytics import YOLO

    device = args.device if args.device == "cpu" else int(args.device)
    model = YOLO(args.model)
    start = time.perf_counter()
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=device, seed=args.seed, deterministic=True,
                project=os.path.join(REPO_ROOT, "runs"), name=args.name, exist_ok=True)
    seconds = time.perf_counter() - start

    metrics = model.val(data=args.data, imgsz=args.imgsz, device=device)
    csv_path = os.path.join(REPO_ROOT, "results", "yolo_training.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    is_new_file = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new_file:
            writer.writerow(["name", "device", "model", "epochs", "imgsz", "batch", "seed",
                             "train_seconds", "val_map50", "val_map50_95"])
        writer.writerow([args.name, args.device, args.model, args.epochs, args.imgsz, args.batch,
                         args.seed, f"{seconds:.0f}", f"{metrics.box.map50:.4f}", f"{metrics.box.map:.4f}"])
    print(f"Training took {seconds / 60:.1f} min. Weights: runs/{args.name}/weights/best.pt")


if __name__ == "__main__":     # required on Windows (dataloader workers start new processes)
    main()
