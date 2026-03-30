# Emotion Detection Project

This project is organized so `App.jsx` stays minimal and real logic lives in dedicated modules:

- Image upload/drag-drop input in React (`src/components`)
- Prediction service layer (`src/services`)
- Model training workspace (`ml/`)

## Frontend structure

```text
src/
  App.jsx
  pages/
    HomePage.jsx
  components/
    CameraPanel.jsx
    PredictionPanel.jsx
  hooks/
    useCameraStream.js
  services/
    predictionApi.js
```

## Run frontend

```bash
npm install
npm run dev
```

## Model training workspace

See `ml/README.md` for:

- Webcam face capture per label
- Emotion classifier training
- Optional YOLO face detector training

## Important note

`src/services/predictionApi.js` now calls a local backend at `http://127.0.0.1:8000/predict`.

To use your Colab-trained model:

1. Place files here:
   - `models/emotion_classifier.keras`
   - `models/labels.txt`
2. Start backend:
   - `source .venv/bin/activate`
   - `python ml/serve_emotion_api.py --model-path models/emotion_classifier.keras --labels-path models/labels.txt`
3. Start frontend:
   - `npm run dev`
