import { useState } from 'react'
import './App.css'

const endpoint = import.meta.env.VITE_CLASSIFY_URL?.trim() || '/api/predict'

async function predictEmoji(text) {
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  })

  if (!response.ok) throw new Error('Prediction request failed')

  const predictions = await response.json()
  if (!predictions || typeof predictions !== 'object' || Array.isArray(predictions)) {
    throw new Error('Invalid classification response')
  }
  return predictions
}

function ModelResult({ title, detail, prediction, waiting, unavailable, tone }) {
  const hasPrediction = typeof prediction?.emoji === 'string' && prediction.emoji.trim()
  const status = waiting ? 'Classifying…' : hasPrediction ? 'Prediction' : 'Awaiting prediction'

  return (
    <article className={`model model--${tone}`}>
      <div className="model-intro">
        <h3>{title}</h3>
        <p>{detail}</p>
      </div>
      <div className="model-result" aria-live="polite">
        <span className="result-emoji" aria-hidden={!hasPrediction} role={hasPrediction ? 'img' : undefined}
          aria-label={hasPrediction ? `Predicted emoji ${prediction.emoji}` : undefined}>
          {hasPrediction ? prediction.emoji : '—'}
        </span>
        <div>
          <strong>{hasPrediction ? 'Predicted emoji' : waiting ? status : unavailable ? 'Unavailable' : status}</strong>
          {hasPrediction && prediction.label && <p>{prediction.label}</p>}
        </div>
      </div>
    </article>
  )
}

export default function App() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [submittedText, setSubmittedText] = useState('')
  const [error, setError] = useState('')
  const [waiting, setWaiting] = useState(false)

  async function classify(event) {
    event.preventDefault()
    const input = text.trim()
    if (!input || waiting) return

    setResult(null)
    setSubmittedText('')
    setError('')

    setWaiting(true)
    try {
      const predictions = await predictEmoji(input)
      setResult(predictions)
      setSubmittedText(input)
    } catch {
      setError('Could not get predictions. Check that the backend is running and try again.')
    } finally {
      setWaiting(false)
    }
  }

  return (
    <main className="workspace">
      <header className="intro">
        <div className="emoji-mark" aria-hidden="true">✦</div>
        <h1>Emoji classifier<span>.</span></h1>
        <p>Enter a sentence and compare the emoji each model predicts.</p>
      </header>

      <form className="composer" onSubmit={classify}>
        <label htmlFor="classification-input">Text to classify</label>
        <textarea
          id="classification-input"
          placeholder="I finally finished my project!"
          rows={4}
          value={text}
          onChange={(event) => setText(event.target.value)}
          disabled={waiting}
          required
        />
        <div className="form-footer">
          <p role="status">{error}</p>
          <button type="submit" disabled={!text.trim() || waiting}>
            {waiting ? 'Classifying…' : 'Classify text'}
          </button>
        </div>
      </form>

      <section aria-labelledby="results-heading" aria-busy={waiting}>
        <h2 id="results-heading">Model predictions</h2>
        {submittedText && <p className="submitted">Results for “{submittedText}”</p>}
        <div className="models">
          <ModelResult
            title="Fine-tuned model"
            detail="Pretrained Hugging Face model"
            tone="lavender"
            prediction={result?.transformer_model}
            waiting={waiting}
            unavailable={result !== null}
          />
          <ModelResult
            title="Our PyTorch model"
            detail="Trained from scratch"
            tone="mint"
            prediction={result?.custom_model}
            waiting={waiting}
            unavailable={result !== null}
          />
        </div>
      </section>
    </main>
  )
}
