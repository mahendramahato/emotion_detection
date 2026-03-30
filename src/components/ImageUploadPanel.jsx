import { useRef, useState } from 'react'

function ImageUploadPanel({ onImageReady }) {
  const [previewUrl, setPreviewUrl] = useState('')
  const [error, setError] = useState('')
  const fileInputRef = useRef(null)

  function readFile(file) {
    if (!file) {
      return
    }

    if (!file.type.startsWith('image/')) {
      setError('Please upload an image file.')
      return
    }

    setError('')
    const reader = new FileReader()
    reader.onload = (event) => {
      const dataUrl = event.target?.result
      if (typeof dataUrl === 'string') {
        setPreviewUrl(dataUrl)
        onImageReady(dataUrl)
      }
    }
    reader.readAsDataURL(file)
  }

  function handleFileChange(event) {
    const [file] = event.target.files || []
    readFile(file)
  }

  function handleDrop(event) {
    event.preventDefault()
    const [file] = event.dataTransfer.files || []
    readFile(file)
  }

  function handleDragOver(event) {
    event.preventDefault()
  }

  function openFilePicker() {
    fileInputRef.current?.click()
  }

  return (
    <article className="card">
      <h2>Image Input</h2>
      <p>Upload or drag-and-drop an image to run emotion detection.</p>

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="file-input"
        onChange={handleFileChange}
      />

      <button type="button" onClick={openFilePicker}>
        Choose Image
      </button>

      <div className="drop-zone" onDrop={handleDrop} onDragOver={handleDragOver}>
        Drag and drop image here
      </div>

      {previewUrl ? (
        <div className="image-preview">
          <img src={previewUrl} alt="Uploaded preview" />
        </div>
      ) : null}

      {error ? <p className="error">{error}</p> : null}
    </article>
  )
}

export default ImageUploadPanel
