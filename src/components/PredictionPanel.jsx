function PredictionPanel({ prediction, error }) {
  return (
    <article className="card">
      <h2>Prediction Output</h2>
      {error ? <p className="error">{error}</p> : null}

      {prediction ? (
        <div className="result">
          <p>
            Predicted Emotion: <strong>{prediction.emotion}</strong>
          </p>
          <p>
            Confidence: <strong>{prediction.confidence}%</strong>
          </p>
        </div>
      ) : (
        <p>No image analyzed yet.</p>
      )}
    </article>
  )
}

export default PredictionPanel
