import { useEffect, useState } from 'react'

export default function SessionConfigPanel({ sessionId }) {
  const SIGNALING_SERVER = import.meta.env.VITE_SIGNALING_URL || 'http://localhost:8080'
  const [config, setConfig] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (!sessionId) return
    // Delay the first fetch slightly so WebRTC handshake can register the session
    const timer = setTimeout(fetchConfig, 1500)
    return () => clearTimeout(timer)
  }, [sessionId])

  const fetchConfig = async () => {
    setLoading(true)
    try {
      const res = await fetch(`${SIGNALING_SERVER}/api/session/config?sessionId=${encodeURIComponent(sessionId)}`)
      if (!res.ok) {
        // Session not registered yet (e.g. WebRTC handshake still in progress) – silently retry
        setConfig(null)
        return
      }
      const json = await res.json()
      // Only store if response has the expected shape
      if (json && json.predictor && json.voice_predictor) {
        setConfig(json)
      } else {
        setConfig(null)
      }
    } catch (err) {
      // Network error – don't crash, just clear
      setConfig(null)
    } finally {
      setLoading(false)
    }
  }

  const updateConfig = async (patch) => {
    if (!sessionId) return
    setLoading(true)
    try {
      const body = { sessionId, ...patch }
      await fetch(`${SIGNALING_SERVER}/api/session/config`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      })
      // refresh
      await fetchConfig()
    } catch (err) {
      console.error('Failed to update session config:', err)
    } finally {
      setLoading(false)
    }
  }

  if (!sessionId) return null

  return (
    <div className="session-config-panel card">
      <h3>Session Toggles</h3>
      {loading && !config && <div style={{ fontSize: 12, color: '#888' }}>Loading toggles...</div>}
      {config && (
        <div>
          <div>
            <strong>Predictor</strong>
            <div>
              <label>
                <input
                  type="checkbox"
                  checked={config.predictor.append_adaptive_features}
                  onChange={(e) => updateConfig({ predictor: { append_adaptive_features: e.target.checked } })}
                /> Append adaptive perturbation (safe)
              </label>
            </div>
            <div>
              <label>
                <input
                  type="checkbox"
                  checked={config.predictor.replace_with_zscores}
                  onChange={(e) => updateConfig({ predictor: { replace_with_zscores: e.target.checked } })}
                /> Replace inputs with adaptive z-scores (experimental)
              </label>
            </div>
            <div>
              <label>
                <input
                  type="checkbox"
                  checked={config.predictor.apply_calibration}
                  onChange={(e) => updateConfig({ predictor: { apply_calibration: e.target.checked } })}
                /> Apply calibration adjustments
              </label>
            </div>
          </div>

          <div style={{ marginTop: 8 }}>
            <strong>Voice Predictor</strong>
            <div>
              <label>
                <input
                  type="checkbox"
                  checked={config.voice_predictor.append_adaptive_adjustment}
                  onChange={(e) => updateConfig({ voice_predictor: { append_adaptive_adjustment: e.target.checked } })}
                /> Small adaptive adjustment to voice predictions
              </label>
            </div>
            <div>
              <label>
                <input
                  type="checkbox"
                  checked={config.voice_predictor.apply_calibration}
                  onChange={(e) => updateConfig({ voice_predictor: { apply_calibration: e.target.checked } })}
                /> Apply voice calibration
              </label>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
