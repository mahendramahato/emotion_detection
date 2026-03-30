import argparse
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture face images from webcam into a labeled dataset folder."
    )
    parser.add_argument(
        "--label",
        required=True,
        help="Emotion label to store captured images under (example: happy).",
    )
    parser.add_argument(
        "--output-dir",
        default="datasets/emotions",
        help="Root output dataset directory.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=300,
        help="Maximum number of face crops to save.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    label_dir = Path(args.output_dir) / args.label
    label_dir.mkdir(parents=True, exist_ok=True)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    count = 0
    print("Press 'c' to capture frame, 'q' to quit.")

    while count < args.max_images:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(
            frame,
            f"Label: {args.label} | Captured: {count}/{args.max_images}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Face Capture", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("c") and len(faces) > 0:
            x, y, w, h = faces[0]
            face = frame[y : y + h, x : x + w]
            face = cv2.resize(face, (64, 64))
            image_path = label_dir / f"{count:04d}.jpg"
            cv2.imwrite(str(image_path), face)
            count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {count} images to {label_dir}")


if __name__ == "__main__":
    main()
