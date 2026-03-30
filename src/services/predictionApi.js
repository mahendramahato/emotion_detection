const API_BASE_URL = 'http://127.0.0.1:8000'

export async function detectEmotion(frameDataUrl) {
  if (!frameDataUrl) {
    throw new Error('No frame captured.')
  }

  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: frameDataUrl }),
  })

  const payload = await response.json()
  if (!response.ok) {
    throw new Error(payload.error || 'Prediction failed.')
  }

  return payload
}
