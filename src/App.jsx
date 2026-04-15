import { useEffect, useRef, useState } from 'react'
import EEGCapture from './components/EEGCapture'
import WebRTCClient from './components/WebRTCClient'
import PredictionDisplay from './components/PredictionDisplay'
import ProfileManager from './components/ProfileManager'
import CalibrationMode from './components/CalibrationMode'
import PCAInspector from './components/PCAInspector'
import FeatureImportance from './components/FeatureImportance'
import AdaptiveNormalizerPanel from './components/AdaptiveNormalizerPanel'
import SessionConfigPanel from './components/SessionConfigPanel'
import { profileStorage } from './utils/profileStorage'
import logo from './work10.png'
import { useLanguage } from './context/LanguageContext'

const PCA_DIMENSIONS = ['arousal', 'valence', 'expectation']

const buildPcaSignature = (samples = []) => {
  if (!samples.length) return null

  const signature = {}

  PCA_DIMENSIONS.forEach(dimension => {
    const contributions = {}
    let total = 0

    samples.forEach(sample => {
      const entries = sample.featureImportance?.[dimension] || []
      entries.forEach(entry => {
        const component = Number(entry.component)
        const contribution = Number(entry.contribution)
        if (!Number.isFinite(component) || !Number.isFinite(contribution) || contribution <= 0) return
        contributions[component] = (contributions[component] || 0) + contribution
        total += contribution
      })
    })

    if (total > 0) {
      signature[dimension] = Object.entries(contributions)
        .map(([component, weight]) => ({
          component: Number(component),
          weight: weight / total
        }))
        .sort((a, b) => b.weight - a.weight)
        .slice(0, 5)
    }
  })

  return Object.keys(signature).length ? signature : null
}

const selectCalibrationSamples = (emotion, samples = []) => {
  if (!samples.length) return samples
  if (samples.length < 12) return samples

  const sortedByArousal = [...samples].sort((a, b) => a.arousal - b.arousal)
  const portion = Math.max(6, Math.round(sortedByArousal.length * 0.4))

  if (emotion === 'happy') {
    return sortedByArousal.slice(-portion)
  }

  if (emotion === 'sad') {
    return sortedByArousal.slice(0, portion)
  }

  // Neutral: keep middle band near median arousal
  const medianIndex = Math.floor(sortedByArousal.length / 2)
  const medianArousal = sortedByArousal[medianIndex].arousal
  const tolerance = 5
  const neutralBand = samples.filter(sample => Math.abs(sample.arousal - medianArousal) <= tolerance)
  return neutralBand.length >= 6 ? neutralBand : samples
}

const asNumber = (value) => (Number.isFinite(value) ? value : null)

const diffMs = (start, end) => (
  Number.isFinite(start) && Number.isFinite(end) ? Math.max(0, end - start) : null
)

const formatTimestampMs = (value) => {
  if (!Number.isFinite(value)) return '-'
  const date = new Date(value)
  return `${date.toLocaleTimeString([], { hour12: false })}.${String(value % 1000).padStart(3, '0')}`
}

const normalizeTimingEvent = (event = {}) => {
  const localUpload = asNumber(event.local_upload_send_ms)
  const cloudReceived = asNumber(event.cloud_received_ms)
  const cloudStart = asNumber(event.cloud_compute_start_ms)
  const cloudEnd = asNumber(event.cloud_compute_end_ms)
  const cloudSend = asNumber(event.cloud_download_send_ms)
  const localReceived = asNumber(event.local_download_received_ms)
  const decodeStart = asNumber(event.local_decode_start_ms)
  const decodeEnd = asNumber(event.local_decode_end_ms)
  const drawStart = asNumber(event.drawing_start_ms)
  const drawEnd = asNumber(event.drawing_end_ms)

  return {
    packetId: event.packetId || null,
    timeline_ms: {
      local_upload_send_ms: localUpload,
      cloud_received_ms: cloudReceived,
      cloud_compute_start_ms: cloudStart,
      cloud_compute_end_ms: cloudEnd,
      cloud_download_send_ms: cloudSend,
      local_download_received_ms: localReceived,
      local_decode_start_ms: decodeStart,
      local_decode_end_ms: decodeEnd,
      drawing_start_ms: drawStart,
      drawing_end_ms: drawEnd
    },
    timeline_readable: {
      local_upload_send: formatTimestampMs(localUpload),
      cloud_received: formatTimestampMs(cloudReceived),
      cloud_compute_start: formatTimestampMs(cloudStart),
      cloud_compute_end: formatTimestampMs(cloudEnd),
      cloud_download_send: formatTimestampMs(cloudSend),
      local_download_received: formatTimestampMs(localReceived),
      local_decode_start: formatTimestampMs(decodeStart),
      local_decode_end: formatTimestampMs(decodeEnd),
      drawing_start: formatTimestampMs(drawStart),
      drawing_end: formatTimestampMs(drawEnd)
    },
    durations_ms: {
      cloud_compute_ms: diffMs(cloudStart, cloudEnd),
      cloud_pipeline_ms: diffMs(cloudReceived, cloudSend),
      local_decode_ms: diffMs(decodeStart, decodeEnd),
      local_draw_ms: diffMs(drawStart, drawEnd),
      local_post_download_to_draw_ms: diffMs(localReceived, drawEnd),
      client_end_to_end_ms: diffMs(localUpload, drawEnd)
    }
  }
}

function App() {
  const [sessionActive, setSessionActive] = useState(false)
  const [eegData, setEegData] = useState(null)
  const [predictions, setPredictions] = useState([])
  const [voicePredictions, setVoicePredictions] = useState([])
  const [voiceLivePoint, setVoiceLivePoint] = useState(null)
  const [connectionState, setConnectionState] = useState('idle')
  const [sessionId, setSessionId] = useState(null)
  const [scrollY, setScrollY] = useState(0)
  const [pcaLoadings, setPcaLoadings] = useState(null)
  const [selectedComponent, setSelectedComponent] = useState(null)
  const [activeProfile, setActiveProfile] = useState(null)
  const [calibrationMode, setCalibrationMode] = useState(false)
  const [calibrationProfile, setCalibrationProfile] = useState(null)
  const [calibrationData, setCalibrationData] = useState({})
  const [isCollectingCalibration, setIsCollectingCalibration] = useState(false)
  const [currentCalibrationEmotion, setCurrentCalibrationEmotion] = useState(null)
  const [calibrationSampleCounts, setCalibrationSampleCounts] = useState({})
  const [voiceCalibrationSampleCounts, setVoiceCalibrationSampleCounts] = useState({})
  const [calibrationStreamReady, setCalibrationStreamReady] = useState(false)
  const [sessionError, setSessionError] = useState(null)
  const [voiceCaptureActive, setVoiceCaptureActive] = useState(false)
  const [timingEvents, setTimingEvents] = useState([])
  const [latestTiming, setLatestTiming] = useState(null)
  const [introActive, setIntroActive] = useState(false)  // disable splash to avoid blank white on first load
  const [introDone, setIntroDone] = useState(true)
  const [introPrimaryVisible, setIntroPrimaryVisible] = useState(true)
  const [introSecondaryVisible, setIntroSecondaryVisible] = useState(true)
  const introTimeoutsRef = useRef([])
    const calibrationBuffersRef = useRef({})
    const voiceCalibrationBuffersRef = useRef({})
    const calibrationActiveRef = useRef(false)
    const currentCalibrationEmotionRef = useRef(null)
    const calibrationDataRef = useRef({})
  const { t, language, toggleLanguage } = useLanguage()
  const calibrationSessionRunning = sessionActive || calibrationMode

  useEffect(() => {
    const handleScroll = () => setScrollY(window.scrollY)
    window.addEventListener('scroll', handleScroll)
    return () => window.removeEventListener('scroll', handleScroll)
  }, [])

  // Splash is disabled; keep effect inert unless introActive is re-enabled
  useEffect(() => {
    if (!introActive) return undefined
    const timeouts = [
      setTimeout(() => setIntroPrimaryVisible(true), 150),
      setTimeout(() => setIntroSecondaryVisible(true), 850),
      setTimeout(() => setIntroDone(true), 3150),
      setTimeout(() => setIntroActive(false), 4950)
    ]
    introTimeoutsRef.current = timeouts
    return () => {
      introTimeoutsRef.current.forEach(clearTimeout)
    }
  }, [introActive])

  useEffect(() => {
    if (typeof document === 'undefined') return undefined
    if (!introActive) {
      document.body.style.overflow = ''
      return undefined
    }

    const originalOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      document.body.style.overflow = originalOverflow
    }
  }, [introActive])

    useEffect(() => {
      calibrationActiveRef.current = isCollectingCalibration
    }, [isCollectingCalibration])

    useEffect(() => {
      currentCalibrationEmotionRef.current = currentCalibrationEmotion
    }, [currentCalibrationEmotion])

  useEffect(() => {
    // Load active profile on mount
    const profile = profileStorage.getActiveProfile()
    if (profile && profile.isCalibrated) {
      setActiveProfile(profile)
    }
    // Fetch PCA loadings for inspector
    const signalingServer = import.meta.env.VITE_SIGNALING_URL || 'http://localhost:8080'
    fetch(`${signalingServer}/api/pca-loadings`)
      .then(res => res.json())
      .then(data => setPcaLoadings(data))
      .catch(err => console.error('Failed to fetch PCA loadings', err))
  }, [])

  const handleProfileSelected = (profile) => {
    setActiveProfile(profile)
    setSessionError(null)
  }

  const handleStartCalibration = (profile) => {
    setCalibrationProfile(profile)
    setCalibrationMode(true)
    setSessionError(null)
    setConnectionState('idle')
    setCalibrationData({})
    setVoiceCalibrationSampleCounts({})
    setCalibrationStreamReady(false)
    calibrationDataRef.current = {}
    voiceCalibrationBuffersRef.current = {}
    
    // Start a calibration session with a unique ID
    const calibrationSessionId = `calibration_${Date.now()}`
    setSessionId(calibrationSessionId)
    setSessionActive(true) // Activate session to start WebRTC
    setPredictions([]) // Clear previous predictions
    setVoicePredictions([])
    setVoiceLivePoint(null)
  }

  const handleCalibrationComplete = () => {
    // Use ref to ensure we have the latest finalized calibration data
    const latestData = calibrationDataRef.current
    console.log('📊 Calibration data to save:', latestData)
    const hasAllStates = ['neutral', 'happy', 'sad'].every(emotion => latestData[emotion])
    
    if (calibrationProfile && hasAllStates) {
      const updatedProfile = profileStorage.saveCalibration(calibrationProfile.userId, latestData)
      console.log('✅ Updated profile:', updatedProfile)
      console.log('📍 Reference points:', updatedProfile.referencePoints)
      
      setActiveProfile(updatedProfile)
      setCalibrationMode(false)
      setCalibrationProfile(null)
      setCalibrationData({})
      setCalibrationStreamReady(false)
      calibrationDataRef.current = {}

      // If a session is active, push FULL calibration to backend so it applies immediately
      if (sessionId) {
        fetch(`${signalingServer}/api/set-thresholds`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ 
            sessionId, 
            calibration: updatedProfile.referencePoints,  // Send full reference points
            thresholds: updatedProfile.thresholds  // Legacy fallback
          })
        }).then(res => res.json())
          .then(data => console.log('✅ Calibration applied to backend:', data))
          .catch(err => console.error('❌ Failed to push calibration to server', err))
      }
    } else {
      console.error('❌ Calibration incomplete:', {
        hasProfile: !!calibrationProfile,
        dataKeys: Object.keys(latestData),
        calibrationData: latestData
      })
    }
  }

  const handleCalibrationCancel = () => {
    setCalibrationMode(false)
    setCalibrationProfile(null)
    setCalibrationData({})
    setVoiceCalibrationSampleCounts({})
    voiceCalibrationBuffersRef.current = {}
    setCalibrationStreamReady(false)
    calibrationDataRef.current = {}
    voiceCalibrationBuffersRef.current = {}
    setIsCollectingCalibration(false)
    setCurrentCalibrationEmotion(null)
    setVoicePredictions([])
    setVoiceLivePoint(null)
    
    // Stop the calibration session
    setSessionActive(false)
    setConnectionState('idle')
    setPredictions([])
    setVoicePredictions([])
    setVoiceLivePoint(null)
  }

  const handleCalibrationDataCollection = (emotion, isStarting) => {
    if (isStarting) {
      // Start collecting data for this emotion
      console.log(`🎬 Starting collection for ${emotion}`)
      setIsCollectingCalibration(true)
      setCurrentCalibrationEmotion(emotion)
      setCalibrationData(prev => {
        const next = { ...prev }
        delete next[emotion]
        calibrationDataRef.current = next
        return next
      })
      calibrationBuffersRef.current = {
        ...calibrationBuffersRef.current,
        [emotion]: []
      }
      voiceCalibrationBuffersRef.current = {
        ...voiceCalibrationBuffersRef.current,
        [emotion]: []
      }
      setCalibrationSampleCounts(prev => ({
        ...prev,
        [emotion]: 0
      }))
      setVoiceCalibrationSampleCounts(prev => ({
        ...prev,
        [emotion]: 0
      }))
      return
    }

    // Stop collecting and calculate averages using the *latest* state
    setIsCollectingCalibration(false)

    const faceData = calibrationBuffersRef.current[emotion] || []
    const voiceData = voiceCalibrationBuffersRef.current[emotion] || []
    console.log(`🛑 Stopping collection for ${emotion}, collected face ${faceData.length} / voice ${voiceData.length}`)

    let averaged = null
    if (faceData.length) {
      const selectedSamples = selectCalibrationSamples(emotion, faceData)
      if (selectedSamples.length !== faceData.length) {
        console.log(`🎯 Using ${selectedSamples.length}/${faceData.length} face samples for ${emotion}`)
      }

      const avgArousal = selectedSamples.reduce((sum, p) => sum + p.arousal, 0) / selectedSamples.length
      const avgValence = selectedSamples.reduce((sum, p) => sum + p.valence, 0) / selectedSamples.length
      const avgExpectation = selectedSamples.reduce((sum, p) => sum + p.expectation, 0) / selectedSamples.length
      const pcaSignature = buildPcaSignature(selectedSamples)

      averaged = {
        arousal: avgArousal,
        valence: avgValence,
        expectation: avgExpectation
      }

      if (pcaSignature) {
        averaged.pcaSignature = pcaSignature
        console.log(`🧬 PCA signature for ${emotion}:`, pcaSignature)
      }
    }

    if (voiceData.length) {
      const selectedVoice = selectCalibrationSamples(emotion, voiceData)
      if (selectedVoice.length !== voiceData.length) {
        console.log(`🔊 Using ${selectedVoice.length}/${voiceData.length} voice samples for ${emotion}`)
      }
      const voiceAvgArousal = selectedVoice.reduce((sum, p) => sum + p.arousal, 0) / selectedVoice.length
      const voiceAvgValence = selectedVoice.reduce((sum, p) => sum + p.valence, 0) / selectedVoice.length
      const voiceAvgExpectation = selectedVoice.reduce((sum, p) => sum + p.expectation, 0) / selectedVoice.length
      if (!averaged) averaged = { arousal: 0, valence: 0, expectation: 0 }
      averaged.voice = {
        arousal: voiceAvgArousal,
        valence: voiceAvgValence,
        expectation: voiceAvgExpectation
      }
    }

    if (averaged) {
      console.log(`📊 Averaged ${emotion}:`, averaged)
      setCalibrationData(prev => {
        const next = {
          ...prev,
          [emotion]: averaged
        }
        calibrationDataRef.current = next
        return next
      })
    } else {
      console.warn(`⚠️ No data collected for ${emotion}`)
    }

    setCurrentCalibrationEmotion(null)
  }

  const inviteLink = sessionId 
    ? `${window.location.origin}?session=${sessionId}`
    : null

  const handleStartSession = () => {
    if (!activeProfile || !activeProfile.isCalibrated) {
      setSessionError(t('app.errors.profileRequired'))
      return
    }
    const newSessionId = `session_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`
    setSessionError(null)
    setConnectionState('idle')
    setSessionId(newSessionId)
    setSessionActive(true)
    setPredictions([])
    setVoicePredictions([])
    setVoiceLivePoint(null)
  }

  const handleStopSession = async () => {
    // Call backend to explicitly stop the session
    if (sessionId) {
      try {
        const signalingServer = import.meta.env.VITE_SIGNALING_URL || 'http://localhost:8080'
        await fetch(`${signalingServer}/api/stop-session`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sessionId })
        })
        console.log('✅ Session stopped on backend')
      } catch (error) {
        console.error('❌ Failed to stop session on backend:', error)
      }
    }
    
    setSessionActive(false)
    setConnectionState('idle')
    setSessionError(null)
    setPredictions([])
    setVoicePredictions([])
    setVoiceLivePoint(null)
  }

  const handleEEGData = (data) => {
    setEegData(data)
  }

  const handlePrediction = (prediction) => {
    if (!prediction) return

    // Always log incoming predictions for debugging
    console.log('📨 Received prediction:', prediction)

    const nowMs = Date.now()
    const timing = prediction?.metadata?.timing || {}
    const eventRecord = {
      packetId: prediction.packetId || null,
      local_upload_send_ms: timing.local_upload_send_ms ?? null,
      cloud_received_ms: timing.cloud_received_ms ?? null,
      cloud_compute_start_ms: timing.cloud_compute_start_ms ?? null,
      cloud_compute_end_ms: timing.cloud_compute_end_ms ?? null,
      cloud_download_send_ms: timing.cloud_download_send_ms ?? null,
      local_download_received_ms: timing.local_download_received_ms ?? nowMs,
      local_decode_start_ms: timing.local_decode_start_ms ?? null,
      local_decode_end_ms: timing.local_decode_end_ms ?? null,
      drawing_start_ms: null,
      drawing_end_ms: null
    }

    requestAnimationFrame(() => {
      const drawingStartMs = Date.now()
      requestAnimationFrame(() => {
        const drawingEndMs = Date.now()
        const finalized = {
          ...eventRecord,
          drawing_start_ms: drawingStartMs,
          drawing_end_ms: drawingEndMs
        }
        setLatestTiming(finalized)
        setTimingEvents(prev => [...prev, finalized].slice(-200))
      })
    })

    if (calibrationMode && !calibrationStreamReady) {
      setCalibrationStreamReady(true)
    }

    // If collecting calibration data, store it in mutable buffer (avoids stale state)
    if (calibrationActiveRef.current && currentCalibrationEmotionRef.current) {
      const emotion = currentCalibrationEmotionRef.current
      const buffer = calibrationBuffersRef.current[emotion] || []
      buffer.push({
        arousal: prediction.arousal,
        valence: prediction.valence,
        expectation: prediction.expectation,
        featureImportance: prediction.feature_importance || null
      })
      calibrationBuffersRef.current[emotion] = buffer
      setCalibrationSampleCounts(prev => ({
        ...prev,
        [emotion]: buffer.length
      }))
      console.log(`📥 Collecting ${emotion}: sample #${buffer.length}`)
    }

    // Always update predictions display
    setPredictions(prev => {
      const updated = [...prev, prediction]
      return updated.slice(-100)
    })
  }

  const handleVoicePrediction = (prediction) => {
    const voiceActive = prediction?.metadata?.voice_active !== false
    const voicePoint = {
      ...prediction,
      adaptive_scores: prediction.adaptive_scores || {},
      adaptive_n_samples: prediction.adaptive_n_samples ?? 0
    }

    setVoiceLivePoint(voicePoint)

    if (!voiceActive) {
      return
    }

    if (calibrationMode && !calibrationStreamReady) {
      setCalibrationStreamReady(true)
    }

    if (calibrationActiveRef.current && currentCalibrationEmotionRef.current) {
      const emotion = currentCalibrationEmotionRef.current
      const buffer = voiceCalibrationBuffersRef.current[emotion] || []
      buffer.push({
        arousal: prediction.arousal,
        valence: prediction.valence,
        expectation: prediction.expectation
      })
      voiceCalibrationBuffersRef.current[emotion] = buffer
      setVoiceCalibrationSampleCounts(prev => ({
        ...prev,
        [emotion]: buffer.length
      }))
    }

    setVoicePredictions(prev => {
      const updated = [...prev, voicePoint]
      return updated.slice(-100)
    })
  }

  const downloadTimingLogs = () => {
    if (!timingEvents.length) return
    const normalizedLogs = timingEvents.map(normalizeTimingEvent)
    const exportPayload = {
      sessionId,
      exportedAt: new Date().toISOString(),
      totalEvents: normalizedLogs.length,
      events: normalizedLogs
    }
    const blob = new Blob([JSON.stringify(exportPayload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `timing-logs-${sessionId || 'session'}-${Date.now()}.json`
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
    URL.revokeObjectURL(url)
  }

  const copyInviteLink = () => {
    if (inviteLink) {
      navigator.clipboard.writeText(inviteLink)
      const btn = document.activeElement
      const originalText = btn.textContent
      btn.textContent = t('app.buttons.copied')
      setTimeout(() => btn.textContent = originalText, 2000)
    }
  }

  const profileMetadata = activeProfile ? {
    userId: activeProfile.userId,
    name: activeProfile.name || activeProfile.userId,
    profileId: activeProfile.userId,
    profileName: activeProfile.name || activeProfile.userId,
    sessionType: calibrationMode ? 'calibration' : 'realtime'
  } : {
    userId: 'guest',
    name: 'Guest',
    profileId: 'guest'
  }

  const totalCalibrationSamples = Object.values(calibrationSampleCounts || {}).reduce((sum, count) => sum + count, 0)
  const recentTiming = timingEvents.slice(-50)
  const effectiveHz = (() => {
    if (recentTiming.length < 2) return 0
    const first = recentTiming[0].local_download_received_ms
    const last = recentTiming[recentTiming.length - 1].local_download_received_ms
    const seconds = Math.max(0.001, (last - first) / 1000)
    return (recentTiming.length - 1) / seconds
  })()
  const avgPointMs = (() => {
    if (!recentTiming.length) return 0
    const values = recentTiming
      .map(item => {
        if (!item.local_upload_send_ms || !item.drawing_end_ms) return null
        return item.drawing_end_ms - item.local_upload_send_ms
      })
      .filter(v => Number.isFinite(v))
    if (!values.length) return 0
    return values.reduce((a, b) => a + b, 0) / values.length
  })()
  const latestTimingSummary = latestTiming ? normalizeTimingEvent(latestTiming) : null
  const connectionStateLabel = t(`app.connection.states.${connectionState}`) || connectionState
  const calibrationEmotionLabel = currentCalibrationEmotion ? t(`app.stats.calibrationEmotions.${currentCalibrationEmotion}`) : null
  const calibrationDisplay = currentCalibrationEmotion ? (calibrationEmotionLabel || currentCalibrationEmotion.toUpperCase()) : null
  const samplesLabel = t('app.stats.samplesSuffix')
  const languageToggleLabel = language === 'ja' ? 'ENGLISH' : '日本語'
  const languageToggleAria = language === 'ja' ? '英語表示に切り替え' : 'Switch interface to Japanese'

  const liveStats = [
    {
      label: t('app.stats.sessionLabel'),
      value: sessionActive ? t('app.stats.recording') : t('app.stats.idle'),
      meta: connectionStateLabel,
      accent: sessionActive ? 'bg-emerald-500' : 'bg-zinc-400'
    },
    {
      label: t('app.stats.profileLabel'),
      value: activeProfile?.name || t('app.stats.profileUnset'),
      meta: activeProfile
        ? (activeProfile.isCalibrated ? t('app.stats.profileCalibrated') : t('app.stats.profileNeedsCalibration'))
        : t('app.stats.profileTapToAdd'),
      accent: activeProfile?.isCalibrated ? 'bg-black' : 'bg-amber-500'
    },
    {
      label: t('app.stats.predictionsLabel'),
      value: predictions.length,
      meta: t('app.stats.predictionsMeta'),
      accent: 'bg-indigo-500'
    },
    {
      label: t('app.stats.calibrationLabel'),
      value: calibrationMode
        ? (calibrationDisplay || t('app.stats.calibrationInProgress'))
        : t('app.stats.calibrationStandby'),
      meta: `${totalCalibrationSamples} ${samplesLabel}`,
      accent: calibrationMode ? 'bg-rose-500' : 'bg-zinc-300'
    }
  ]

  return (
    <div className="relative min-h-screen overflow-hidden bg-[#f6f6f4] text-zinc-900">
      {introActive && (
        <div className={`fixed inset-0 z-[60] flex flex-col items-center justify-center bg-[#f6f6f4] text-zinc-900 transition-opacity duration-[1600ms] ${introDone ? 'pointer-events-none opacity-0' : 'opacity-100'}`}>
          <div className="text-center">
            <p className={`text-[clamp(1rem,2vw,1.35rem)] font-light uppercase tracking-[0.55em] text-zinc-500 transition-opacity duration-900 ${introPrimaryVisible ? 'opacity-100' : 'opacity-0'}`}>
              {t('app.intro.primary')}
            </p>
            <p className={`mt-6 text-[clamp(1.5rem,3.2vw,2rem)] font-light uppercase tracking-[0.5em] text-zinc-500 transition-opacity duration-900 ${introSecondaryVisible ? 'opacity-100' : 'opacity-0'}`}>
              {t('app.intro.secondary')}
            </p>
          </div>
        </div>
      )}
      <div className="pointer-events-none fixed inset-0">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_top,#ffffff,transparent_55%)]" />
        <div
          className="absolute -top-40 left-1/2 h-[38rem] w-[38rem] -translate-x-1/2 rounded-full bg-black/[0.04] blur-[220px]"
          style={{ transform: `translate(-50%, ${scrollY * 0.18}px)` }}
        />
        <div
          className="absolute -bottom-32 right-8 h-[32rem] w-[32rem] rounded-full bg-black/[0.06] blur-[180px]"
          style={{ transform: `translateY(${-scrollY * 0.15}px)` }}
        />
      </div>

      <div className="relative z-10 mx-auto max-w-6xl space-y-16 px-4 py-12 sm:px-8">
        <header
          className="space-y-8"
          style={{
            transform: `translateY(${scrollY * 0.1}px)`,
            opacity: Math.max(1 - scrollY / 320, 0.35)
          }}
        >
          <div className="flex flex-col gap-8 md:flex-row md:items-end md:justify-between">
            <div className="space-y-4">
              <p className="text-xs tracking-[0.4em] text-zinc-500 uppercase">{t('app.hero.eyebrow')}</p>
              <h1 className="text-4xl font-light leading-tight text-zinc-900 sm:text-5xl">
                {t('app.hero.title')}
              </h1>
              <p className="max-w-2xl text-base text-zinc-600">
                {t('app.hero.description')}
              </p>
              <div className="flex flex-wrap items-center gap-3 text-sm text-zinc-500">
                <span className="h-[6px] w-[6px] rounded-full bg-black" aria-hidden></span>
                <span>{t('app.hero.tech')}</span>
                {sessionId && (
                  <span className="text-xs uppercase tracking-[0.2em] text-zinc-400">{sessionId}</span>
                )}
              </div>
            </div>

            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-end">
              <button
                type="button"
                onClick={toggleLanguage}
                aria-label={languageToggleAria}
                className="self-end rounded-full border border-black/10 px-6 py-3 text-xs uppercase tracking-[0.3em] text-zinc-600 transition hover:border-black hover:text-black sm:self-auto"
              >
                {languageToggleLabel}
              </button>
              <div
                className={`flex items-center gap-3 rounded-full border px-5 py-2 text-sm capitalize transition-colors ${
                  connectionState === 'connected'
                    ? 'border-emerald-500 text-emerald-600'
                    : connectionState === 'connecting'
                    ? 'border-amber-500 text-amber-600'
                    : connectionState === 'blocked'
                    ? 'border-rose-500 text-rose-600'
                    : 'border-zinc-300 text-zinc-500'
                }`}
              >
                <span className="relative flex h-2 w-2">
                  <span className={`absolute inline-flex h-full w-full rounded-full opacity-70 animate-ping ${
                    connectionState === 'connected'
                      ? 'bg-emerald-500'
                      : connectionState === 'connecting'
                      ? 'bg-amber-500'
                      : connectionState === 'blocked'
                      ? 'bg-rose-500'
                      : 'bg-zinc-400'
                  }`} />
                  <span className={`relative inline-flex h-2 w-2 rounded-full ${
                    connectionState === 'connected'
                      ? 'bg-emerald-600'
                      : connectionState === 'connecting'
                      ? 'bg-amber-500'
                      : connectionState === 'blocked'
                      ? 'bg-rose-500'
                      : 'bg-zinc-400'
                  }`} />
                </span>
                {connectionStateLabel}
              </div>

              {!sessionActive ? (
                <button
                  onClick={handleStartSession}
                  className="group inline-flex items-center justify-center gap-3 rounded-full border border-black bg-black px-8 py-3 text-white transition-transform duration-300 hover:-translate-y-0.5"
                >
                  <span className="text-xs uppercase tracking-[0.3em]">{t('app.buttons.startSession')}</span>
                  <span className="h-2 w-2 rounded-full bg-white"></span>
                </button>
              ) : (
                <button
                  onClick={handleStopSession}
                  className="inline-flex items-center justify-center gap-3 rounded-full border border-zinc-900 px-8 py-3 text-zinc-900 transition-all duration-300 hover:bg-zinc-900 hover:text-white"
                >
                  <span className="text-xs uppercase tracking-[0.3em]">{t('app.buttons.stopSession')}</span>
                  <span className="h-2 w-2 rounded-full bg-red-500"></span>
                </button>
              )}

              {inviteLink && (
                <button
                  onClick={copyInviteLink}
                  className="rounded-full border border-zinc-300 px-6 py-3 text-xs uppercase tracking-[0.3em] text-zinc-500 transition hover:border-black hover:text-black"
                >
                  {t('app.buttons.shareLink')}
                </button>
              )}
            </div>
          </div>

          {sessionError && (
            <p className="text-sm text-rose-600">{sessionError}</p>
          )}
        </header>

        <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {liveStats.map((stat) => (
            <div
              key={stat.label}
              className="rounded-[28px] border border-black/5 bg-white p-5 shadow-[0_15px_50px_rgba(15,23,42,0.08)]"
            >
              <div className="flex items-center justify-between text-xs uppercase tracking-[0.3em] text-zinc-400">
                <span>{stat.label}</span>
                <span className={`h-2 w-2 rounded-full ${stat.accent}`}></span>
              </div>
              <div className="mt-3 text-3xl font-light text-zinc-900">{stat.value}</div>
              <p className="mt-2 text-sm text-zinc-500">{stat.meta}</p>
            </div>
          ))}
        </section>

        <section className="rounded-[28px] border border-black/5 bg-white p-6 shadow-[0_15px_50px_rgba(15,23,42,0.08)]">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm uppercase tracking-[0.2em] text-zinc-500">Timing Diagnostics</h3>
            <div className="flex items-center gap-3">
              <div className="text-sm text-zinc-600">
                {effectiveHz.toFixed(2)} Hz · {avgPointMs.toFixed(1)} ms/point
              </div>
              <button
                type="button"
                onClick={downloadTimingLogs}
                disabled={!timingEvents.length}
                className="rounded-full border border-zinc-300 px-4 py-2 text-xs uppercase tracking-[0.2em] text-zinc-600 transition hover:border-black hover:text-black disabled:cursor-not-allowed disabled:opacity-40"
              >
                Download Logs JSON
              </button>
            </div>
          </div>
          <div className="grid gap-3 text-sm text-zinc-700 md:grid-cols-2 lg:grid-cols-4">
            <div>Upload (local): {latestTiming?.local_upload_send_ms ?? '-'}</div>
            <div>Received (cloud): {latestTiming?.cloud_received_ms ?? '-'}</div>
            <div>Compute start (cloud): {latestTiming?.cloud_compute_start_ms ?? '-'}</div>
            <div>Compute end (cloud): {latestTiming?.cloud_compute_end_ms ?? '-'}</div>
            <div>Download send (cloud): {latestTiming?.cloud_download_send_ms ?? '-'}</div>
            <div>Download recv (local): {latestTiming?.local_download_received_ms ?? '-'}</div>
            <div>Decode start (local): {latestTiming?.local_decode_start_ms ?? '-'}</div>
            <div>Decode end (local): {latestTiming?.local_decode_end_ms ?? '-'}</div>
            <div>Drawing start: {latestTiming?.drawing_start_ms ?? '-'}</div>
            <div>Drawing end: {latestTiming?.drawing_end_ms ?? '-'}</div>
          </div>
          <div className="mt-4 grid gap-2 rounded-2xl border border-zinc-200/80 bg-zinc-50 p-4 text-xs text-zinc-600 md:grid-cols-2 lg:grid-cols-3">
            <div>Upload (local): {latestTimingSummary?.timeline_readable.local_upload_send ?? '-'}</div>
            <div>Cloud received: {latestTimingSummary?.timeline_readable.cloud_received ?? '-'}</div>
            <div>Cloud compute: {latestTimingSummary?.durations_ms.cloud_compute_ms ?? '-'} ms</div>
            <div>Cloud pipeline: {latestTimingSummary?.durations_ms.cloud_pipeline_ms ?? '-'} ms</div>
            <div>Local draw: {latestTimingSummary?.durations_ms.local_draw_ms ?? '-'} ms</div>
            <div>Client end-to-end: {latestTimingSummary?.durations_ms.client_end_to_end_ms ?? '-'} ms</div>
          </div>
        </section>

        <section className="grid gap-8 lg:grid-cols-[1.15fr_0.85fr]">
          <div
            className="transition-transform duration-700"
            style={{ transform: `translateY(${Math.max(0, 60 - scrollY * 0.4)}px)` }}
          >
            <EEGCapture
              active={calibrationSessionRunning}
              onDataUpdate={handleEEGData}
              pcaLoadings={pcaLoadings}
              selectedComponent={selectedComponent}
            />
          </div>
          <div
            className="transition-transform duration-700"
            style={{ transform: `translateY(${Math.max(0, 60 - scrollY * 0.35)}px)` }}
          >
            <ProfileManager
              onProfileSelected={handleProfileSelected}
              onStartCalibration={handleStartCalibration}
            />
          </div>
        </section>

        <section
          className="transition-transform duration-700"
          style={{ transform: `translateY(${Math.max(0, 60 - scrollY * 0.3)}px)` }}
        >
          <PredictionDisplay
            predictions={predictions}
            connectionState={connectionState}
            activeThresholds={activeProfile ? activeProfile.thresholds : null}
            voicePredictions={voicePredictions}
            voiceLivePoint={voiceLivePoint}
            voiceCaptureActive={voiceCaptureActive}
          />
        </section>

        <section className="grid gap-8 lg:grid-cols-2">
          <div
            className="transition-transform duration-700"
            style={{ transform: `translateY(${Math.max(0, 60 - scrollY * 0.25)}px)` }}
          >
            <FeatureImportance
              latestPrediction={predictions.length > 0 ? predictions[predictions.length - 1] : null}
              pcaLoadings={pcaLoadings}
            />
          </div>
          <div
            className="transition-transform duration-700"
            style={{ transform: `translateY(${Math.max(0, 60 - scrollY * 0.25)}px)` }}
          >
            <PCAInspector
              onSelectComponent={setSelectedComponent}
              selectedComponent={selectedComponent}
              pcaLoadings={pcaLoadings}
            />
          </div>
        </section>

        <section
          className="transition-transform duration-700"
          style={{ transform: `translateY(${Math.max(0, 60 - scrollY * 0.2)}px)` }}
        >
          <SessionConfigPanel sessionId={sessionId} />
          <AdaptiveNormalizerPanel
            predictions={predictions}
            voicePredictions={voicePredictions}
            pcaLoadings={pcaLoadings}
          />
        </section>

        <footer className="py-10 text-center text-xs uppercase tracking-[0.4em] text-zinc-400">
          {t('app.footer')}
        </footer>
      </div>

      {calibrationSessionRunning && (
        <WebRTCClient
          sessionId={sessionId}
          eegData={eegData}
          onPrediction={handlePrediction}
          onVoicePrediction={handleVoicePrediction}
          onVoiceActivity={setVoiceCaptureActive}
          onConnectionStateChange={setConnectionState}
          profileCalibration={activeProfile?.referencePoints || null}
          profileThresholds={activeProfile?.thresholds || null}
          profileMetadata={profileMetadata}
          enableVoice={true}
          onBlockingError={(message) => {
            setSessionError(message)
            setSessionActive(false)
          }}
        />
      )}

      {calibrationMode && (
        <CalibrationMode
          profile={calibrationProfile}
          onComplete={handleCalibrationComplete}
          onCancel={handleCalibrationCancel}
          onDataCollected={handleCalibrationDataCollection}
          connectionState={connectionState}
          sampleCounts={calibrationSampleCounts}
          voiceSampleCounts={voiceCalibrationSampleCounts}
          predictionsReady={calibrationStreamReady}
        />
      )}
    </div>
  )
}

export default App
