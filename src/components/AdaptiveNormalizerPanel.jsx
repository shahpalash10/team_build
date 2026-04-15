import { useState, useMemo } from 'react'
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer,
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  BarChart, Bar, Cell, ReferenceLine
} from 'recharts'

/**
 * AdaptiveNormalizerPanel
 *
 * Visualises the live output of the per-session AdaptiveNormalizer:
 *  - Face panel  : 10 PCA component scores (0-100, 50 = user's own average)
 *  - Voice panel : top-N raw feature scores sorted by divergence from 50
 *
 * Scores explained:
 *   50  = the user's running average for that feature / component
 *   90+ = unusually high activation right now
 *   10- = unusually low activation right now
 *
 * Props
 * ─────
 * predictions          array  - face predictions (each has adaptive_pca_scores, adaptive_n_samples)
 * voicePredictions     array  - voice predictions (each has adaptive_scores, adaptive_n_samples)
 * pcaLoadings          object - optional, supplies PC labels
 */

const COLORS = [
  '#18181b', '#3f3f46', '#71717a', '#a1a1aa', '#d4d4d8',
  '#e4e4e7', '#f4f4f5', '#f9f9f9', '#fafafa', '#ffffff'
]

const ACCENT_COLORS = [
  '#0f172a', '#1e3a5f', '#1e40af', '#0369a1', '#0891b2',
  '#0d9488', '#059669', '#65a30d', '#ca8a04', '#dc2626'
]

// Score below 30 or above 70 is meaningfully divergent
const divergence = (score) => Math.abs(score - 50)

const scoreColor = (score) => {
  if (score >= 80) return '#dc2626'     // red   – very high
  if (score >= 65) return '#ea580c'     // orange
  if (score >= 55) return '#0d9488'     // teal  – slightly above average
  if (score <= 20) return '#7c3aed'     // purple – very low
  if (score <= 35) return '#2563eb'     // blue  – slightly below average
  return '#71717a'                      // grey  – near average
}

const WARMUP_TARGET = 100 // n_samples before scores are fully calibrated

function WarmupBar({ nSamples, label }) {
  const pct = Math.min(100, Math.round((nSamples / WARMUP_TARGET) * 100))
  const ready = nSamples >= WARMUP_TARGET
  return (
    <div className="flex items-center gap-3">
      <span className="w-24 shrink-0 text-xs text-zinc-500">{label}</span>
      <div className="relative h-1.5 flex-1 rounded-full bg-zinc-100">
        <div
          className={`h-full rounded-full transition-all duration-500 ${ready ? 'bg-emerald-500' : 'bg-zinc-400'}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className={`w-16 text-right text-xs ${ready ? 'text-emerald-600' : 'text-zinc-400'}`}>
        {ready ? 'calibrated' : `${nSamples} / ${WARMUP_TARGET}`}
      </span>
    </div>
  )
}

function ScorePill({ score }) {
  return (
    <span
      className="inline-block rounded-full px-2 py-0.5 text-[10px] font-semibold text-white"
      style={{ backgroundColor: scoreColor(score) }}
    >
      {score.toFixed(0)}
    </span>
  )
}

// Custom radar dot that colours by divergence
const RadarDot = (props) => {
  const { cx, cy, payload } = props
  if (!cx || !cy) return null
  return <circle cx={cx} cy={cy} r={4} fill={scoreColor(payload?.score ?? 50)} stroke="white" strokeWidth={1} />
}

export default function AdaptiveNormalizerPanel({ predictions = [], voicePredictions = [], pcaLoadings }) {
  const [activeTab, setActiveTab] = useState('face')
  const [historyLength, setHistoryLength] = useState(60)

  // ── Derived data ─────────────────────────────────────────────────────────

  const faceNSamples = predictions.at(-1)?.adaptive_n_samples ?? 0
  const voiceNSamples = voicePredictions.at(-1)?.adaptive_n_samples ?? 0

  const getLabel = (idx) => {
    if (!pcaLoadings?.components) return `PC${idx + 1}`
    const match = pcaLoadings.components.find(c => c.component === idx)
    return match?.label ? `PC${idx + 1}\n${match.label}` : `PC${idx + 1}`
  }

  // Current radar snapshot — last prediction's scores
  const radarData = useMemo(() => {
    const last = predictions.at(-1)
    if (!last?.adaptive_pca_scores) return []
    return last.adaptive_pca_scores.map((score, idx) => ({
      subject: `PC${idx + 1}`,
      label: getLabel(idx),
      score: Number(score.toFixed(1)),
      fullMark: 100
    }))
  }, [predictions, pcaLoadings])

  // Time-series — one entry per prediction, columns = PC1…PC10
  const historyData = useMemo(() => {
    const slice = predictions.slice(-historyLength)
    return slice.map((p, i) => {
      const row = { t: i + 1 }
      if (p.adaptive_pca_scores) {
        p.adaptive_pca_scores.forEach((s, idx) => {
          row[`PC${idx + 1}`] = Number(s.toFixed(1))
        })
      }
      return row
    })
  }, [predictions, historyLength])

  // Which PCs are most active on average (highest divergence from 50)
  const topPCs = useMemo(() => {
    if (!predictions.length) return []
    const recent = predictions.slice(-30)
    const n = recent[0]?.adaptive_pca_scores?.length ?? 0
    return Array.from({ length: n }, (_, i) => {
      const avg = recent.reduce((sum, p) => sum + (p.adaptive_pca_scores?.[i] ?? 50), 0) / recent.length
      return { idx: i, label: `PC${i + 1}`, avg, div: divergence(avg) }
    })
      .sort((a, b) => b.div - a.div)
      .slice(0, 5)
      .map(pc => pc.label)
  }, [predictions])

  // Voice: top features by divergence from 50 in latest prediction
  const voiceBarData = useMemo(() => {
    const last = voicePredictions.at(-1)
    if (!last?.adaptive_scores) return []
    return Object.entries(last.adaptive_scores)
      .map(([name, score]) => ({ name, score: Number(score.toFixed(1)), div: divergence(score) }))
      .sort((a, b) => b.div - a.div)
      .slice(0, 20)
  }, [voicePredictions])

  // Voice time-series — top 5 features by max divergence over history
  const voiceTopFeatures = useMemo(() => {
    if (!voicePredictions.length) return []
    const allNames = new Set(voicePredictions.flatMap(p => Object.keys(p.adaptive_scores || {})))
    return Array.from(allNames)
      .map(name => {
        const maxDiv = voicePredictions.reduce((m, p) => Math.max(m, divergence(p.adaptive_scores?.[name] ?? 50)), 0)
        return { name, maxDiv }
      })
      .sort((a, b) => b.maxDiv - a.maxDiv)
      .slice(0, 5)
      .map(f => f.name)
  }, [voicePredictions])

  const voiceHistoryData = useMemo(() => {
    return voicePredictions.slice(-historyLength).map((p, i) => {
      const row = { t: i + 1 }
      voiceTopFeatures.forEach(name => {
        row[name] = Number((p.adaptive_scores?.[name] ?? 50).toFixed(1))
      })
      return row
    })
  }, [voicePredictions, voiceTopFeatures, historyLength])

  // ── Render helpers ────────────────────────────────────────────────────────

  const isEmpty = predictions.length === 0 && voicePredictions.length === 0

  return (
    <div className="rounded-[28px] border border-black/5 bg-white shadow-[0_20px_60px_rgba(15,23,42,0.08)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-100 px-6 py-5">
        <div>
          <h3 className="text-xs uppercase tracking-[0.3em] text-zinc-400">Adaptive Normalizer</h3>
          <p className="mt-1 text-[11px] text-zinc-400 max-w-md">
            Per-session running distribution. Score 50 = user's own average. 80+ = unusually high. 20− = unusually low.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {/* Tab switcher */}
          {['face', 'voice'].map(tab => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`rounded-full px-4 py-1.5 text-xs font-medium uppercase tracking-[0.2em] transition ${
                activeTab === tab ? 'bg-black text-white' : 'border border-black/10 text-zinc-500 hover:border-black'
              }`}
            >
              {tab}
            </button>
          ))}

          {/* History window */}
          <select
            value={historyLength}
            onChange={e => setHistoryLength(Number(e.target.value))}
            className="rounded-full border border-black/10 px-3 py-1.5 text-xs text-zinc-600 focus:outline-none"
          >
            <option value={30}>30 frames</option>
            <option value={60}>60 frames</option>
            <option value={120}>120 frames</option>
          </select>
        </div>
      </div>

      {isEmpty ? (
        <div className="py-16 text-center text-sm text-zinc-400">
          <div className="mb-2 text-2xl animate-pulse">📡</div>
          Start a session to see adaptive normalizer data
        </div>
      ) : (
        <div className="space-y-6 p-6">
          {/* Warmup status */}
          <div className="space-y-2 rounded-2xl border border-zinc-100 bg-zinc-50 p-4">
            <p className="mb-3 text-[10px] uppercase tracking-[0.3em] text-zinc-400">Normalizer warmup</p>
            <WarmupBar nSamples={faceNSamples} label="Face PCA" />
            <WarmupBar nSamples={voiceNSamples} label="Voice" />
          </div>

          {/* ── FACE TAB ── */}
          {activeTab === 'face' && (
            <div className="space-y-6">
              {/* Current snapshot grid */}
              {radarData.length > 0 && (
                <div>
                  <p className="mb-3 text-[10px] uppercase tracking-[0.3em] text-zinc-400">
                    Current frame — 10 PCA components
                  </p>
                  <div className="grid grid-cols-5 gap-2 sm:grid-cols-10">
                    {radarData.map(d => (
                      <div
                        key={d.subject}
                        className="flex flex-col items-center gap-1 rounded-xl border border-zinc-100 bg-zinc-50 py-2"
                      >
                        <span className="text-[9px] font-medium text-zinc-400">{d.subject}</span>
                        <ScorePill score={d.score} />
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Radar */}
              {radarData.length > 0 && (
                <div>
                  <p className="mb-3 text-[10px] uppercase tracking-[0.3em] text-zinc-400">
                    Radar snapshot — deviation from personal baseline
                  </p>
                  <ResponsiveContainer width="100%" height={280}>
                    <RadarChart data={radarData} margin={{ top: 10, right: 30, bottom: 10, left: 30 }}>
                      <PolarGrid stroke="#e4e4e7" />
                      <PolarAngleAxis
                        dataKey="subject"
                        tick={{ fontSize: 11, fill: '#71717a' }}
                      />
                      <PolarRadiusAxis
                        angle={90}
                        domain={[0, 100]}
                        tickCount={5}
                        tick={{ fontSize: 9, fill: '#a1a1aa' }}
                      />
                      <Radar
                        name="Score"
                        dataKey="score"
                        stroke="#18181b"
                        fill="#18181b"
                        fillOpacity={0.12}
                        dot={<RadarDot />}
                      />
                    </RadarChart>
                  </ResponsiveContainer>
                  <p className="text-center text-[10px] text-zinc-400">
                    50 = personal baseline · Outer ring = 100 (extreme high) · Inner = 0 (extreme low)
                  </p>
                </div>
              )}

              {/* Time-series — top 5 most divergent PCs */}
              {historyData.length > 1 && topPCs.length > 0 && (
                <div>
                  <p className="mb-3 text-[10px] uppercase tracking-[0.3em] text-zinc-400">
                    History — top {topPCs.length} most active components
                  </p>
                  <ResponsiveContainer width="100%" height={220}>
                    <LineChart data={historyData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f4f4f5" />
                      <XAxis
                        dataKey="t"
                        tick={{ fontSize: 10, fill: '#a1a1aa' }}
                        label={{ value: 'frames', position: 'insideBottomRight', offset: -5, fontSize: 10, fill: '#a1a1aa' }}
                      />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: '#a1a1aa' }} />
                      <ReferenceLine y={50} stroke="#d4d4d8" strokeDasharray="4 4" label={{ value: 'baseline', fill: '#a1a1aa', fontSize: 9 }} />
                      <Tooltip
                        contentStyle={{ fontSize: 11, borderRadius: 12, border: '1px solid #e4e4e7' }}
                        formatter={(val, name) => [val.toFixed(1), name]}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      {topPCs.map((pc, i) => (
                        <Line
                          key={pc}
                          type="monotone"
                          dataKey={pc}
                          stroke={ACCENT_COLORS[i % ACCENT_COLORS.length]}
                          dot={false}
                          strokeWidth={1.5}
                          isAnimationActive={false}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          )}

          {/* ── VOICE TAB ── */}
          {activeTab === 'voice' && (
            <div className="space-y-6">
              {/* Current bar snapshot */}
              {voiceBarData.length > 0 && (
                <div>
                  <p className="mb-3 text-[10px] uppercase tracking-[0.3em] text-zinc-400">
                    Current frame — top 20 most divergent voice features
                  </p>
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={voiceBarData} layout="vertical" margin={{ left: 120, right: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f4f4f5" horizontal={false} />
                      <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 10, fill: '#a1a1aa' }} />
                      <YAxis
                        type="category"
                        dataKey="name"
                        tick={{ fontSize: 9, fill: '#71717a' }}
                        width={115}
                      />
                      <ReferenceLine x={50} stroke="#d4d4d8" strokeDasharray="4 4" />
                      <Tooltip
                        contentStyle={{ fontSize: 11, borderRadius: 12, border: '1px solid #e4e4e7' }}
                        formatter={(val) => [`${val.toFixed(1)} / 100`, 'score']}
                      />
                      <Bar dataKey="score" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                        {voiceBarData.map((entry) => (
                          <Cell key={entry.name} fill={scoreColor(entry.score)} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                  <p className="mt-1 text-center text-[10px] text-zinc-400">
                    Centre line (50) = personal baseline
                  </p>
                </div>
              )}

              {/* Voice history — top 5 features */}
              {voiceHistoryData.length > 1 && voiceTopFeatures.length > 0 && (
                <div>
                  <p className="mb-3 text-[10px] uppercase tracking-[0.3em] text-zinc-400">
                    History — top {voiceTopFeatures.length} most active voice features
                  </p>
                  <ResponsiveContainer width="100%" height={220}>
                    <LineChart data={voiceHistoryData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f4f4f5" />
                      <XAxis dataKey="t" tick={{ fontSize: 10, fill: '#a1a1aa' }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: '#a1a1aa' }} />
                      <ReferenceLine y={50} stroke="#d4d4d8" strokeDasharray="4 4" label={{ value: 'baseline', fill: '#a1a1aa', fontSize: 9 }} />
                      <Tooltip
                        contentStyle={{ fontSize: 11, borderRadius: 12, border: '1px solid #e4e4e7' }}
                        formatter={(val, name) => [val.toFixed(1), name]}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      {voiceTopFeatures.map((name, i) => (
                        <Line
                          key={name}
                          type="monotone"
                          dataKey={name}
                          stroke={ACCENT_COLORS[i % ACCENT_COLORS.length]}
                          dot={false}
                          strokeWidth={1.5}
                          isAnimationActive={false}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}

              {voiceBarData.length === 0 && (
                <div className="py-10 text-center text-sm text-zinc-400">
                  No voice data yet — enable voice capture and speak
                </div>
              )}
            </div>
          )}

          {/* Legend */}
          <div className="flex flex-wrap gap-3 rounded-2xl border border-zinc-100 bg-zinc-50 px-4 py-3 text-[10px] text-zinc-500">
            <span className="font-medium text-zinc-700">Score guide:</span>
            {[['80–100', '#dc2626', 'extreme high'], ['65–79', '#ea580c', 'elevated'], ['35–64', '#71717a', 'near baseline'], ['21–34', '#2563eb', 'reduced'], ['0–20', '#7c3aed', 'extreme low']].map(([range, color, label]) => (
              <span key={range} className="flex items-center gap-1">
                <span className="inline-block h-2 w-2 rounded-full" style={{ backgroundColor: color }} />
                {range} {label}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
