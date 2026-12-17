import { useState } from 'react'
import axios from 'axios'

const API = 'http://127.0.0.1:8000/api/v1'

export default function App() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')

  async function analyzeText(e) {
    e.preventDefault()
    setError('')
    setResult(null)
    try {
      const response = await axios.post(`${API}/analyze/text`, { text })
      setResult(response.data)
    } catch (err) {
      setError(err.response?.data?.detail || 'Backend unavailable. Start FastAPI first.')
    }
  }

  return <main className="shell">
    <p className="eyebrow">MULTIMODAL INTELLIGENCE</p>
    <h1>Cross-Domain <span>Vibe Translator</span></h1>
    <p className="intro">Describe a vibe, then translate it across text, visuals and music.</p>
    <form onSubmit={analyzeText} className="card">
      <label htmlFor="vibe">Describe your vibe</label>
      <textarea id="vibe" value={text} onChange={e => setText(e.target.value)} placeholder="e.g. rainy evening, nostalgic, calm but hopeful..." />
      <button disabled={!text.trim()}>Analyze text</button>
    </form>
    {error && <p className="error">{error}</p>}
    {result && <pre className="card output">{JSON.stringify(result, null, 2)}</pre>}
    <p className="foot">Prototype only. Vibe labels are approximate, subjective descriptors.</p>
  </main>
}
