# ML Workspace

This folder is for data collection and model training.

## 1) Create Python environment

```bash
cd ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Capture emotion images from webcam

Run this once per emotion label (`happy`, `sad`, `neutral`, `angry`, etc.):

```bash
python capture_faces.py --label happy --max-images 300
python capture_faces.py --label sad --max-images 300
python capture_faces.py --label neutral --max-images 300
```

Press:
- `c` to capture a face crop
- `q` to quit

Images are saved under `datasets/emotions/<label>/`.

## 3) Train emotion classifier

```bash
python train_emotion_classifier.py
```

Outputs:
- `models/emotion_classifier.keras`
- `models/labels.txt`

## 4) Train face detector (optional, advanced)

If you have a YOLO formatted face detection dataset:

```bash
python train_face_detector.py --data datasets/face_detector/data.yaml --epochs 50
```

This produces a fine-tuned detector in `models/face_detector/`.

## Next integration step

Create a backend API endpoint that accepts a captured frame and returns:

```json
{
  "emotion": "Happy",
  "confidence": 93.25
}
```

Then replace the mock logic in `src/services/predictionApi.js`.
