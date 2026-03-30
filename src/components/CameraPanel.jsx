import { useState } from 'react'
import useCameraStream from '../hooks/useCameraStream'

function CameraPanel({ onCapture }) {
  const { videoRef, error, startCamera, stopCamera, captureFrame } =
    useCameraStream()
  const [cameraOn, setCameraOn] = useState(false)

  async function handleStart() {
    const started = await startCamera()
    setCameraOn(started)
  }

  function handleStop() {
    stopCamera()
    setCameraOn(false)
  }

  function handleCapture() {
    const frame = captureFrame()
    if (frame) {
      onCapture(frame)
    }
  }

  return (
    <article className="card">
      <h2>Camera Input</h2>
      <p>Use your laptop webcam to capture frames for face and emotion analysis.</p>

      <div className="camera-frame">
        <video ref={videoRef} autoPlay muted playsInline />
      </div>

      {error ? <p className="error">{error}</p> : null}

      <div className="actions">
        <button type="button" onClick={handleStart}>
          Start Camera
        </button>
        <button type="button" className="secondary" onClick={handleStop}>
          Stop Camera
        </button>
        <button
          type="button"
          className="secondary"
          onClick={handleCapture}
          disabled={!cameraOn}
        >
          Capture Frame
        </button>
      </div>
    </article>
  )
}

export default CameraPanel
