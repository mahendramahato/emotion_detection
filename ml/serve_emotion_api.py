import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import tensorflow as tf
from PIL import Image


DEFAULT_MODEL_PATH = Path("models/emotion_classifier.keras")
DEFAULT_LABELS_PATH = Path("models/labels.txt")


def patch_dense_quantization_compat():
    original_init = tf.keras.layers.Dense.__init__

    def patched_init(self, *args, **kwargs):
        # Newer Keras may save this field; older versions do not accept it.
        kwargs.pop("quantization_config", None)
        return original_init(self, *args, **kwargs)

    tf.keras.layers.Dense.__init__ = patched_init


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve emotion predictions from a .keras model.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Path to .keras model.")
    parser.add_argument("--labels-path", type=Path, default=DEFAULT_LABELS_PATH, help="Path to labels.txt.")
    return parser.parse_args()


def decode_data_url(data_url: str) -> Image.Image:
    if not data_url or "," not in data_url:
        raise ValueError("Invalid data URL payload.")

    _, encoded = data_url.split(",", 1)
    image_bytes = base64.b64decode(encoded)
    return Image.open(BytesIO(image_bytes))


def preprocess(image: Image.Image, image_size: tuple[int, int]) -> np.ndarray:
    gray = image.convert("L")
    resized = gray.resize(image_size)
    # Model already contains a Rescaling layer.
    arr = np.asarray(resized, dtype=np.float32)
    arr = np.expand_dims(arr, axis=(0, -1))
    return arr


def make_handler(model: tf.keras.Model, labels: list[str], image_size: tuple[int, int]):
    class EmotionHandler(BaseHTTPRequestHandler):
        def _write_json(self, status: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self._write_json(200, {"ok": True})

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/predict":
                self._write_json(404, {"error": "Not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(content_length)
                payload = json.loads(raw.decode("utf-8"))
                data_url = payload.get("image")
                image = decode_data_url(data_url)
                x = preprocess(image, image_size)

                probabilities = model.predict(x, verbose=0)[0]
                best_index = int(np.argmax(probabilities))
                confidence = float(probabilities[best_index] * 100.0)
                emotion = labels[best_index] if best_index < len(labels) else str(best_index)

                self._write_json(
                    200,
                    {
                        "emotion": emotion.capitalize(),
                        "confidence": round(confidence, 2),
                    },
                )
            except Exception as error:
                self._write_json(400, {"error": str(error)})

        def log_message(self, format, *args):  # noqa: A003
            return

    return EmotionHandler


def main():
    args = parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    if not args.labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {args.labels_path}")

    labels = [line.strip() for line in args.labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    patch_dense_quantization_compat()
    model = tf.keras.models.load_model(args.model_path, compile=False)
    input_shape = model.input_shape
    image_size = (int(input_shape[2]), int(input_shape[1]))

    handler = make_handler(model, labels, image_size)
    server = HTTPServer((args.host, args.port), handler)
    print(f"Emotion API running at http://{args.host}:{args.port}")
    print(f"Model input size: {image_size[0]}x{image_size[1]}")
    print("POST /predict with JSON: {\"image\": \"data:image/jpeg;base64,...\"}")
    server.serve_forever()


if __name__ == "__main__":
    main()
