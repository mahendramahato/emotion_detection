import { useState } from 'react'
import CameraPanel from '../components/CameraPanel'
import ImageUploadPanel from '../components/ImageUploadPanel'
import PredictionPanel from '../components/PredictionPanel'
import { detectEmotion } from '../services/predictionApi'

function HomePage() {
  const [prediction, setPrediction] = useState(null)
  const [predictionError, setPredictionError] = useState('')
  const [inputMode, setInputMode] = useState('upload')

  async function handleInput(dataUrl) {
    try {
      setPredictionError('')
      const result = await detectEmotion(dataUrl)
      setPrediction(result)
    } catch (error) {
      setPrediction(null)
      setPredictionError(error.message || 'Prediction failed.')
      console.error(error)
    }
  }

  return (
    <main className="page">
      <header className="hero">
        <h1>Emotion Detection</h1>
        <p>
          Upload a photo now and swap to camera input later without changing your
          model pipeline.
        </p>
      </header>

      <section className="input-mode">
        <button
          type="button"
          className={inputMode === 'upload' ? 'mode-button mode-button-active' : 'mode-button secondary'}
          onClick={() => setInputMode('upload')}
        >
          Upload Photo
        </button>
        <button
          type="button"
          className={inputMode === 'camera' ? 'mode-button mode-button-active' : 'mode-button secondary'}
          onClick={() => setInputMode('camera')}
        >
          Camera
        </button>
      </section>

      <section className="grid">
        {inputMode === 'upload' ? (
          <ImageUploadPanel onImageReady={handleInput} />
        ) : (
          <CameraPanel onCapture={handleInput} />
        )}
        <PredictionPanel prediction={prediction} error={predictionError} />
      </section>
    </main>
  )
}

export default HomePage
