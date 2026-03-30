import { useCallback, useEffect, useRef, useState } from 'react'

function useCameraStream() {
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const [error, setError] = useState('')

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
  }, [])

  const startCamera = useCallback(async () => {
    setError('')

    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera is not supported in this browser.')
      return false
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user' },
        audio: false,
      })

      streamRef.current = stream

      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
      return true
    } catch (startError) {
      setError('Unable to access camera. Please allow camera permissions.')
      stopCamera()
      return false
    }
  }, [stopCamera])

  const captureFrame = useCallback(() => {
    if (!videoRef.current) {
      return null
    }

    const video = videoRef.current
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480

    const context = canvas.getContext('2d')
    if (!context) {
      return null
    }

    context.drawImage(video, 0, 0, canvas.width, canvas.height)
    return canvas.toDataURL('image/jpeg', 0.92)
  }, [])

  useEffect(() => stopCamera, [stopCamera])

  return {
    videoRef,
    error,
    startCamera,
    stopCamera,
    captureFrame,
  }
}

export default useCameraStream
