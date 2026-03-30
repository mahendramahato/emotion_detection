import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a face detector with YOLO using your labeled dataset."
    )
    parser.add_argument(
        "--data",
        default="datasets/face_detector/data.yaml",
        help="Path to YOLO dataset YAML file.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Base YOLO checkpoint to fine-tune.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    return parser.parse_args()


def main():
    args = parse_args()
    data_file = Path(args.data)
    if not data_file.exists():
        raise FileNotFoundError(
            f"{data_file} not found. Create YOLO labels and data.yaml first."
        )

    model = YOLO(args.model)
    model.train(
        data=str(data_file),
        epochs=args.epochs,
        imgsz=args.imgsz,
        project="models",
        name="face_detector",
    )


if __name__ == "__main__":
    main()
