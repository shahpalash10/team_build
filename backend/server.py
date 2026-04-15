#!/usr/bin/env python3
"""
WebRTC Emotion Prediction Server
Handles WebRTC connections, receives EEG data via DataChannel, runs inference
"""

import asyncio
import base64
import json
import logging
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional
import uuid

import numpy as np
import cv2
import mediapipe as mp

from aiohttp import web, ClientSession
import aiohttp_cors
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCIceCandidate
from aioice import candidate as ice_candidate
from aiortc.contrib.media import MediaBlackhole

from emotion_predictor_10pca import EmotionPredictor10PCA
from voice_predictor import VoicePredictor, get_default_voice_predictor
from repository_client import RepositoryClient

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global state
peer_connections: Dict[str, RTCPeerConnection] = {}
sessions: Dict[str, 'WebRTCSession'] = {}
active_profile_sessions: Dict[str, str] = {}


def resolve_profile_key(profile_metadata: Optional[dict], session_id: str) -> str:
    if profile_metadata:
        for key in ('profileId', 'userId', 'name'):
            value = profile_metadata.get(key)
            if value:
                return str(value)
    return f"anon::{session_id}"

# Global model paths (used to create predictor instances per session)
model_dir_global: Optional[str] = None
pca_path_global: Optional[str] = None
voice_pca_path_global: Optional[str] = None
voice_models_dir_global: Optional[str] = None
repository_client = RepositoryClient(os.getenv('REPOSITORY_SERVICE_URL'))
# Keep the live backend aligned with the local bamboo/test_mlp server defaults while
# still making silence behavior presentation-friendly (stable center when quiet).
VOICE_SILENCE_RMS_THRESHOLD = float(os.getenv('VOICE_SILENCE_RMS_THRESHOLD', '0.003'))
VOICE_SILENCE_PEAK_THRESHOLD = float(os.getenv('VOICE_SILENCE_PEAK_THRESHOLD', '0.012'))
VOICE_MIN_CHUNK_SECONDS = float(os.getenv('VOICE_MIN_CHUNK_SECONDS', '0.8'))
VOICE_CENTER_VALUE = float(os.getenv('VOICE_CENTER_VALUE', '50.0'))
VOICE_BASELINE_SAMPLES = int(os.getenv('VOICE_BASELINE_SAMPLES', '30'))
VOICE_BASELINE_MIN_STD = float(os.getenv('VOICE_BASELINE_MIN_STD', '2.5'))
VOICE_BASELINE_ZSCALE = float(os.getenv('VOICE_BASELINE_ZSCALE', '12.0'))
VOICE_BASELINE_WARMUP_BLEND = float(os.getenv('VOICE_BASELINE_WARMUP_BLEND', '0.7'))
VOICE_BASELINE_CONTINUOUS_ADAPT = os.getenv('VOICE_BASELINE_CONTINUOUS_ADAPT', '1').strip().lower() in {'1', 'true', 'yes', 'on'}


def extract_voice_calibration(calibration: Optional[dict]) -> Optional[dict]:
    """Extract voice-only reference points from combined calibration payload.

    The calibration may contain nested voice refs (e.g., calibration['happy']['voice']) or direct
    arousal/valence/expectation values. Returns a dict with neutral/happy/sad keys when available.
    """
    if not calibration:
        return None

    voice_cal = {}
    for emotion in ('neutral', 'happy', 'sad'):
        entry = calibration.get(emotion)
        if not isinstance(entry, dict):
            continue
        voice_entry = entry.get('voice') if isinstance(entry.get('voice'), dict) else entry
        if voice_entry:
            voice_cal[emotion] = voice_entry

    return voice_cal or None


def resolve_path(path_str: str) -> str:
    """Resolve relative artifact paths no matter the working directory.

    Tries: absolute → CWD → backend/ → repo root (parent of backend).
    Returns the first existing path; otherwise returns the original string.
    """
    path = Path(path_str)
    if path.is_absolute():
        return str(path)

    candidates = [
        Path.cwd() / path_str,
        Path(__file__).resolve().parent / path_str,
        Path(__file__).resolve().parent.parent / path_str,
    ]

    for cand in candidates:
        if cand.exists():
            return str(cand)

    return str(path)


class SessionMetricsAggregator:
    """Aggregates predictions into 1-second windows for repository storage."""

    def __init__(self, session_id: str, repo_client: RepositoryClient):
        self.session_id = session_id
        self.repo_client = repo_client
        self.enabled = repo_client.enabled if repo_client else False
        self.buffer = []
        self.emotion_counts = Counter()
        self.flush_interval = 1.0
        self.last_flush = time.monotonic()
        self.flush_task = None

    async def add_prediction(self, prediction: Dict):
        if not self.enabled:
            return

        self.buffer.append(prediction)
        emotion = prediction.get('emotion', 'Neutral')
        self.emotion_counts[emotion] += 1

        if (time.monotonic() - self.last_flush) >= self.flush_interval:
            if not self.flush_task or self.flush_task.done():
                self.flush_task = asyncio.create_task(self.flush())

    async def flush(self):
        if not self.enabled or not self.buffer:
            return

        arousals = [p.get('arousal', 0) for p in self.buffer]
        valences = [p.get('valence', 0) for p in self.buffer]
        expectations = [p.get('expectation', 0) for p in self.buffer]

        payload = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'avgArousal': sum(arousals) / len(arousals),
            'avgValence': sum(valences) / len(valences),
            'avgExpectation': sum(expectations) / len(expectations),
            'maxArousal': max(arousals),
            'minArousal': min(arousals),
            'happyCount': self.emotion_counts.get('Happy', 0),
            'neutralCount': self.emotion_counts.get('Neutral', 0),
            'sadCount': self.emotion_counts.get('Sad', 0)
        }

        await self.repo_client.post_metrics(self.session_id, payload)
        self.buffer.clear()
        self.emotion_counts.clear()
        self.last_flush = time.monotonic()


class VoiceMetricsAggregator:
    """Aggregates voice predictions into 1-second windows for repository storage."""

    def __init__(self, session_id: str, repo_client: RepositoryClient):
        self.session_id = session_id
        self.repo_client = repo_client
        self.enabled = repo_client.enabled if repo_client else False
        self.buffer = []
        self.flush_interval = 1.0
        self.last_flush = time.monotonic()
        self.flush_task = None

    async def add_prediction(self, prediction: Dict):
        if not self.enabled:
            return

        self.buffer.append(prediction)
        if (time.monotonic() - self.last_flush) >= self.flush_interval:
            if not self.flush_task or self.flush_task.done():
                self.flush_task = asyncio.create_task(self.flush())

    async def flush(self):
        if not self.enabled or not self.buffer:
            return

        arousals = [p.get('arousal', 0) for p in self.buffer]
        valences = [p.get('valence', 0) for p in self.buffer]
        expectations = [p.get('expectation', 0) for p in self.buffer]

        payload = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'avgArousal': sum(arousals) / len(arousals),
            'avgValence': sum(valences) / len(valences),
            'avgExpectation': sum(expectations) / len(expectations),
            'sampleCount': len(self.buffer)
        }

        await self.repo_client.post_voice_metrics(self.session_id, payload)
        self.buffer.clear()
        self.last_flush = time.monotonic()


class WebRTCSession:
    """Manages a single WebRTC peer connection and data channel"""
    
    def __init__(self, session_id: str, pc: RTCPeerConnection, model_dir: str, pca_path: str,
                 profile_calibration: dict = None, profile_thresholds: dict = None,
                 profile_metadata: dict = None, profile_key: Optional[str] = None,
                 voice_pca_path: Optional[str] = None, voice_models_dir: Optional[str] = None):
        self.session_id = session_id
        self.pc = pc
        self.data_channel = None
        self.packet_count = 0
        self.prediction_count = 0
        self.started_at = datetime.now(timezone.utc)
        self.profile_metadata = profile_metadata or {}
        self.profile_key = profile_key or resolve_profile_key(self.profile_metadata, session_id)
        self.latest_calibration = profile_calibration
        self.metrics_aggregator = SessionMetricsAggregator(session_id, repository_client)
        self.voice_metrics_aggregator = VoiceMetricsAggregator(session_id, repository_client)
        self.repo_client = repository_client
        self.profile_metadata.setdefault('userId', f"anonymous_{session_id}")
        self.profile_metadata.setdefault('name', 'Anonymous')
        self.profile_metadata.setdefault('profileId', self.profile_metadata.get('userId'))
        self.completed = False  # Track if session has been finalized
        self.registered = False  # Track if session has been registered with repository
        self.last_register_attempt = 0.0
        self.register_task = None
        self.voice_pcm_buffer = np.array([], dtype=np.float32)
        self.voice_sample_rate = 16000
        self.voice_baseline_count = 0
        self.voice_baseline_mean = {'arousal': VOICE_CENTER_VALUE, 'valence': VOICE_CENTER_VALUE, 'expectation': VOICE_CENTER_VALUE}
        self.voice_baseline_m2 = {'arousal': 0.0, 'valence': 0.0, 'expectation': 0.0}
        
        # Create a dedicated predictor instance for THIS session
        logger.info(f"🔧 Creating predictor instance for session {session_id}")
        self.predictor = EmotionPredictor10PCA(model_dir=model_dir, pca_path=pca_path)

        # Voice predictor (optional) — prefer MLP if VOICE_PIPELINE=mlp
        try:
            pipeline = os.getenv("VOICE_PIPELINE", "mlp").lower()
            if pipeline == "mlp":
                logger.info(f"🔊 Using MLP voice predictor (VOICE_PIPELINE=mlp)")
                self.voice_predictor = get_default_voice_predictor()
            elif voice_pca_path and voice_models_dir:
                logger.info(f"🔊 Using legacy PCA voice predictor (voice_pca_path={voice_pca_path})")
                self.voice_predictor = VoicePredictor(pca_path=voice_pca_path, models_dir=voice_models_dir)
            else:
                logger.info(f"🔊 Falling back to default voice predictor")
                self.voice_predictor = get_default_voice_predictor()
            logger.info(f"🔊 Voice predictor ready for session {session_id}")
        except Exception as e:
            logger.error(f"❌ Failed to initialize voice predictor: {e}")
            self.voice_predictor = None
        
        # Apply personalized calibration if provided
        if profile_calibration:
            logger.info(f"🎯 Applying calibration to session {session_id}: {profile_calibration}")
            self.predictor.set_calibration(profile_calibration)
        elif profile_thresholds:
            # Legacy threshold support
            logger.info(f"🎯 Applying legacy thresholds to session {session_id}")
            self.predictor.set_thresholds(profile_thresholds)

    async def register_repository_session(self):
        # Only register once - prevent duplicate session creation
        if self.registered:
            logger.debug(f"Session {self.session_id} already registered, skipping")
            return
            
        if not self.repo_client.enabled:
            return
        
        now = time.monotonic()
        if (now - self.last_register_attempt) < 2.0:
            return
        self.last_register_attempt = now
        
        payload = {
            'sessionId': self.session_id,
            'user': {
                'id': self.profile_metadata.get('userId') or f"anonymous_{self.session_id}",
                'name': self.profile_metadata.get('name')
            },
            'profileName': self.profile_metadata.get('profileName'),
            'device': self.profile_metadata.get('device', 'web'),
            'metadata': {
                'profileId': self.profile_metadata.get('profileId'),
                'sessionType': self.profile_metadata.get('sessionType', 'realtime')
            },
            'startedAt': self.started_at.isoformat()
        }
        logger.info(f"📝 Registering session {self.session_id} with repository")
        created = await self.repo_client.create_session(payload)
        if created:
            self.registered = True
        else:
            logger.warning(f"⚠️ Repository registration failed for {self.session_id}; will retry")

    def ensure_repository_registration(self):
        if self.registered or not self.repo_client.enabled:
            return
        if self.register_task and not self.register_task.done():
            return
        self.register_task = asyncio.create_task(self.register_repository_session())

    def _update_voice_baseline(self, arousal: float, valence: float, expectation: float):
        self.voice_baseline_count += 1
        values = {
            'arousal': float(arousal),
            'valence': float(valence),
            'expectation': float(expectation)
        }
        n = float(self.voice_baseline_count)
        for key, value in values.items():
            mean = self.voice_baseline_mean[key]
            delta = value - mean
            mean = mean + (delta / n)
            delta2 = value - mean
            self.voice_baseline_mean[key] = mean
            self.voice_baseline_m2[key] += delta * delta2

    def _voice_baseline_std(self, key: str) -> float:
        if self.voice_baseline_count < 2:
            return VOICE_BASELINE_MIN_STD
        variance = self.voice_baseline_m2[key] / float(self.voice_baseline_count - 1)
        std = float(np.sqrt(max(variance, 1e-9)))
        return max(std, VOICE_BASELINE_MIN_STD)

    def _map_voice_for_display(self, arousal: float, valence: float, expectation: float):
        # Default behavior: lock baseline after warmup so later emotion shifts
        # are measured against the initial user reference (presentation-friendly).
        if VOICE_BASELINE_CONTINUOUS_ADAPT or self.voice_baseline_count < VOICE_BASELINE_SAMPLES:
            self._update_voice_baseline(arousal, valence, expectation)

        values = {'arousal': arousal, 'valence': valence, 'expectation': expectation}
        mapped = {}
        for key, value in values.items():
            mean = self.voice_baseline_mean[key]
            std = self._voice_baseline_std(key)
            z = (float(value) - mean) / std
            mapped[key] = float(np.clip(VOICE_CENTER_VALUE + (z * VOICE_BASELINE_ZSCALE), 0.0, 100.0))

        if VOICE_BASELINE_SAMPLES > 0 and self.voice_baseline_count < VOICE_BASELINE_SAMPLES:
            progress = float(self.voice_baseline_count) / float(VOICE_BASELINE_SAMPLES)
            blend = float(np.clip((1.0 - progress) * VOICE_BASELINE_WARMUP_BLEND, 0.0, 1.0))
            for key in mapped.keys():
                mapped[key] = (VOICE_CENTER_VALUE * blend) + (mapped[key] * (1.0 - blend))

        return mapped

    async def finalize_repository(self):
        # Only finalize once - prevent duplicate completion calls
        if self.completed:
            logger.debug(f"Session {self.session_id} already finalized, skipping")
            return
        
        self.completed = True
        
        if self.metrics_aggregator:
            await self.metrics_aggregator.flush()
        if self.voice_metrics_aggregator:
            await self.voice_metrics_aggregator.flush()

        if not self.repo_client.enabled:
            return

        ended_at = datetime.now(timezone.utc)
        duration = (ended_at - self.started_at).total_seconds()
        
        logger.info(f"📊 Finalizing session {self.session_id}:")
        logger.info(f"   Started: {self.started_at.isoformat()}")
        logger.info(f"   Ended: {ended_at.isoformat()}")
        logger.info(f"   Duration: {duration:.2f}s")
        
        payload = {
            'endedAt': ended_at.isoformat(),
            'durationSec': duration
        }
        if self.latest_calibration:
            payload['calibration'] = self.latest_calibration

        await self.repo_client.complete_session(self.session_id, payload)
        
    async def handle_data_channel_message(self, message):
        """Process incoming data channel messages"""
        try:
            data = json.loads(message)
            msg_type = data.get('type')
            
            if msg_type == 'eeg_packet':
                await self.handle_eeg_packet(data)
            elif msg_type == 'ping':
                await self.handle_ping(data)
            elif msg_type == 'audio_chunk':
                await self.handle_audio_chunk(data)
            else:
                logger.warning(f"Unknown message type: {msg_type}")
                
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse message: {e}")
        except Exception as e:
            logger.error(f"Error handling message: {e}")
    
    async def handle_eeg_packet(self, packet):
        """Process EEG packet and run inference"""
        try:
            self.ensure_repository_registration()

            self.packet_count += 1
            cloud_received_ms = int(time.time() * 1000)
            packet_id = packet.get('packetId')
            timestamp = packet.get('timestamp')
            features = packet.get('payload')  # 1401-dimensional array
            metadata = packet.get('metadata', {})
            local_upload_send_ms = metadata.get('localUploadSendMs')
            
            if not features or len(features) != 1401:
                logger.error(f"Invalid feature length: {len(features) if features else 0}")
                await self.send_error("Invalid EEG packet: expected 1401 features")
                return
            
            # Run prediction
            cloud_compute_start_ms = int(time.time() * 1000)
            inference_start = time.time()
            
            # Log first few features to check variation
            logger.debug(f"Features sample: [{features[0]:.3f}, {features[1]:.3f}, {features[2]:.3f}, ..., {features[-1]:.3f}]")
            
            prediction = self.predictor.predict(features)
            
            inference_time_ms = (time.time() - inference_start) * 1000
            cloud_compute_end_ms = int(time.time() * 1000)

            # Send prediction back to client
            response = {
                'type': 'prediction',
                'packetId': packet_id,
                'timestamp': timestamp,
                'arousal': float(prediction['arousal']),
                'valence': float(prediction['valence']),
                'expectation': float(prediction['expectation']),
                'emotion': prediction['emotion'],
                'confidence': float(prediction['confidence']),
                'feature_importance': prediction.get('feature_importance', {}),
                'adaptive_pca_scores': prediction.get('adaptive_pca_scores', []),
                'adaptive_n_samples': prediction.get('adaptive_n_samples', 0),
                'metadata': {
                    'inference_time_ms': inference_time_ms,
                    'packet_number': self.packet_count,
                    'model_device': str(self.predictor.device),
                    'timing': {
                        'local_upload_send_ms': local_upload_send_ms,
                        'cloud_received_ms': cloud_received_ms,
                        'cloud_compute_start_ms': cloud_compute_start_ms,
                        'cloud_compute_end_ms': cloud_compute_end_ms
                    }
                }
            }
            
            if self.data_channel and self.data_channel.readyState == 'open':
                response['metadata']['timing']['cloud_download_send_ms'] = int(time.time() * 1000)
                self.data_channel.send(json.dumps(response))
                self.prediction_count += 1
                
                # Log performance metrics
                if self.prediction_count % 100 == 0:
                    logger.info(
                        f"Session {self.session_id}: "
                        f"Packets={self.packet_count}, "
                        f"Predictions={self.prediction_count}, "
                        f"Inference={inference_time_ms:.2f}ms"
                    )

            await self.metrics_aggregator.add_prediction(response)
            
        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            await self.send_error(f"Prediction failed: {str(e)}")

    async def handle_audio_chunk(self, packet: dict):
        """Process voice audio chunk and run voice inference."""
        self.ensure_repository_registration()

        if not self.voice_predictor:
            await self.send_error("Voice predictor not initialized")
            return

        payload = packet.get('payload') or {}
        sample_rate = int(payload.get('sampleRate') or payload.get('sample_rate') or 16000)
        pcm_b64 = payload.get('pcm16')
        timestamp = packet.get('timestamp') or time.time()

        if not pcm_b64:
            await self.send_error("Missing audio payload")
            return

        try:
            pcm_bytes = base64.b64decode(pcm_b64)
            pcm = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
            pcm /= 32768.0  # normalize to -1..1

            # Accumulate short client-side audio packets so server-side inference sees
            # roughly the same 800ms window as the local voice test UI.
            if sample_rate != self.voice_sample_rate:
                self.voice_pcm_buffer = np.array([], dtype=np.float32)
                self.voice_sample_rate = sample_rate
            if self.voice_pcm_buffer.size:
                self.voice_pcm_buffer = np.concatenate((self.voice_pcm_buffer, pcm))
            else:
                self.voice_pcm_buffer = pcm.copy()

            min_samples = max(1, int(sample_rate * VOICE_MIN_CHUNK_SECONDS))
            if self.voice_pcm_buffer.size < min_samples:
                logger.debug(
                    f"🎙️ Buffering voice audio: {self.voice_pcm_buffer.size}/{min_samples} samples "
                    f"({self.voice_pcm_buffer.size / sample_rate:.3f}s/{VOICE_MIN_CHUNK_SECONDS:.3f}s)"
                )
                return

            pcm = self.voice_pcm_buffer
            self.voice_pcm_buffer = np.array([], dtype=np.float32)
            
            # Log raw audio stats
            audio_min, audio_max = np.min(pcm), np.max(pcm)
            audio_rms = np.sqrt(np.mean(pcm ** 2))
            audio_peak = np.max(np.abs(pcm))
            logger.info(f"🎵 Raw audio: {len(pcm)} samples | peak={audio_peak:.4f} rms={audio_rms:.4f} range=[{audio_min:.4f}, {audio_max:.4f}]")

            # Keep the UI stable at center when no speech energy is present.
            if audio_rms < VOICE_SILENCE_RMS_THRESHOLD and audio_peak < VOICE_SILENCE_PEAK_THRESHOLD:
                logger.info(
                    f"🔇 Voice chunk centered (below silence gate): peak={audio_peak:.4f} rms={audio_rms:.4f} "
                    f"thresholds peak>={VOICE_SILENCE_PEAK_THRESHOLD:.4f} rms>={VOICE_SILENCE_RMS_THRESHOLD:.4f}"
                )
                centered = {
                    'type': 'voice_prediction',
                    'timestamp': timestamp,
                    'arousal': float(VOICE_CENTER_VALUE),
                    'valence': float(VOICE_CENTER_VALUE),
                    'expectation': float(VOICE_CENTER_VALUE),
                    'adaptive_scores': {},
                    'adaptive_n_samples': 0,
                    'metadata': {
                        'inference_time_ms': 0.0,
                        'sample_rate': sample_rate,
                        'packet_number': self.packet_count,
                        'voice_active': False,
                        'silence_gate': True
                    }
                }
                if self.data_channel and self.data_channel.readyState == 'open':
                    self.data_channel.send(json.dumps(centered))
                return

            inference_start = time.time()
            voice_pred = self.voice_predictor.predict_from_pcm(pcm, sample_rate)
            inference_time_ms = (time.time() - inference_start) * 1000

            # Keep production aligned with local test server output semantics:
            # use MLP adjusted values directly (only unit-range compatibility fix).
            arousal = float(voice_pred.get('arousal', 0))
            valence = float(voice_pred.get('valence', 0))
            expectation = float(voice_pred.get('expectation', 0))
            if arousal <= 1.5 and valence <= 1.5 and expectation <= 1.5:
                arousal *= 100.0
                valence *= 100.0
                expectation *= 100.0
            arousal = float(np.clip(arousal, 0.0, 100.0))
            valence = float(np.clip(valence, 0.0, 100.0))
            expectation = float(np.clip(expectation, 0.0, 100.0))
            raw_arousal, raw_valence, raw_expectation = arousal, valence, expectation

            mapped = self._map_voice_for_display(arousal, valence, expectation)
            arousal = mapped['arousal']
            valence = mapped['valence']
            expectation = mapped['expectation']

            logger.info(
                f"🔊 Voice prediction: A={arousal:.1f}% V={valence:.1f}% E={expectation:.1f}% "
                f"(raw A={raw_arousal:.1f} V={raw_valence:.1f} E={raw_expectation:.1f}, "
                f"baseline_n={self.voice_baseline_count}) | {inference_time_ms:.1f}ms"
            )

            response = {
                'type': 'voice_prediction',
                'timestamp': timestamp,
                'arousal': arousal,
                'valence': valence,
                'expectation': expectation,
                'adaptive_scores': voice_pred.get('adaptive_scores', {}),
                'adaptive_n_samples': voice_pred.get('adaptive_n_samples', 0),
                'metadata': {
            'inference_time_ms': inference_time_ms,
            'sample_rate': sample_rate,
            'packet_number': self.packet_count,
            'voice_active': True,
            'silence_gate': False,
            'baseline_locked': (not VOICE_BASELINE_CONTINUOUS_ADAPT) and (self.voice_baseline_count >= VOICE_BASELINE_SAMPLES),
            'raw': {
                'arousal': raw_arousal,
                'valence': raw_valence,
                'expectation': raw_expectation
            },
                    'baseline_n': self.voice_baseline_count
                }
            }

            if self.data_channel and self.data_channel.readyState == 'open':
                self.data_channel.send(json.dumps(response))
            await self.voice_metrics_aggregator.add_prediction(response)
        except Exception as e:
            logger.error(f"Voice prediction error: {e}", exc_info=True)
            await self.send_error(f"Voice prediction failed: {str(e)}")
    
    async def handle_ping(self, ping_data):
        """Respond to ping with pong"""
        try:
            pong = {
                'type': 'pong',
                'timestamp': ping_data.get('timestamp')
            }
            
            if self.data_channel and self.data_channel.readyState == 'open':
                self.data_channel.send(json.dumps(pong))
                
        except Exception as e:
            logger.error(f"Failed to send pong: {e}")
    
    async def send_error(self, error_message: str):
        """Send error message to client"""
        try:
            error = {
                'type': 'error',
                'error': error_message,
                'timestamp': asyncio.get_event_loop().time()
            }
            
            if self.data_channel and self.data_channel.readyState == 'open':
                self.data_channel.send(json.dumps(error))
                
        except Exception as e:
            logger.error(f"Failed to send error: {e}")

    async def consume_video_track(self, track):
        """Consume an incoming video track and extract mediapipe features"""
        logger.info(f"📹 Starting video track consumer for session {self.session_id}")
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        last_sent = 0
        try:
            while True:
                frame = await track.recv()
                now = time.time()
                
                # Process at ~5Hz to prevent overwhelming ML loop
                if now - last_sent >= 0.2:
                    img = frame.to_ndarray(format="bgr24")
                    results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    
                    if results.multi_face_landmarks:
                        landmarks = results.multi_face_landmarks[0].landmark
                        features = []
                        
                        # Match Web App indices: 1 to 467
                        valid_len = min(468, len(landmarks))
                        for i in range(1, 468):
                            if i < valid_len:
                                features.extend([landmarks[i].x, landmarks[i].y, landmarks[i].z])
                            else:
                                features.extend([0.0, 0.0, 0.0])
                                
                        if len(features) == 1401:
                            packet = {
                                "packetId": f"ios_video_{int(now*1000)}",
                                "timestamp": int(now*1000),
                                "payload": features,
                                "metadata": { "source": "ios_video_backend" }
                            }
                            # Spawn task so we don't block the video receiver
                            asyncio.create_task(self.handle_eeg_packet(packet))
                    
                    last_sent = now
        except Exception as e:
            logger.info(f"Video track consumer stopped for {self.session_id}: {e}")
            face_mesh.close()


async def handle_offer(request):
    """Handle WebRTC offer from client"""
    try:
        params = await request.json()
        session_id = params.get('sessionId')
        offer_sdp = params.get('sdp')
        offer_type = params.get('type')
        profile_calibration = params.get('profileCalibration')  # Full calibration with reference points
        profile_thresholds = params.get('profileThresholds')  # Legacy thresholds for backward compatibility
        profile_metadata = params.get('profileMetadata')
        profile_key = resolve_profile_key(profile_metadata, session_id)
        
        if not all([session_id, offer_sdp, offer_type]):
            return web.json_response(
                {'error': 'Missing required parameters'},
                status=400
            )
        
        existing_session_id = active_profile_sessions.get(profile_key)
        if existing_session_id:
            if existing_session_id in sessions:
                logger.info(f"🔁 Replacing active session {existing_session_id} for profile {profile_key}")
                await cleanup_session(existing_session_id)
            active_profile_sessions.pop(profile_key, None)

        logger.info(f"📨 Received offer for session: {session_id}")
        
        if profile_calibration:
            logger.info(f"🎯 Using personalized calibration: {profile_calibration}")
        elif profile_thresholds:
            logger.info(f"🎯 Using legacy thresholds: {profile_thresholds}")
        
        # Create peer connection and session with its own predictor instance
        pc = RTCPeerConnection()
        session = WebRTCSession(
            session_id, 
            pc, 
            model_dir_global, 
            pca_path_global,
            profile_calibration=profile_calibration,
            profile_thresholds=profile_thresholds,
            profile_metadata=profile_metadata,
            profile_key=profile_key,
            voice_pca_path=voice_pca_path_global,
            voice_models_dir=voice_models_dir_global
        )
        
        peer_connections[session_id] = pc
        sessions[session_id] = session
        active_profile_sessions[profile_key] = session_id
        
        # Handle data channel
        @pc.on("datachannel")
        def on_datachannel(channel):
            logger.info(f"📡 Data channel established: {channel.label}")
            session.data_channel = channel
            
            @channel.on("message")
            async def on_message(message):
                await session.handle_data_channel_message(message)
        
        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            logger.info(f"🔗 Connection state: {pc.connectionState}")
            
            # Don't auto-cleanup on "closed" - only cleanup via explicit /api/stop-session call
            # This prevents premature finalization when transient network issues cause disconnects
            
        @pc.on("track")
        def on_track(track):
            if track.kind == "video":
                logger.info(f"🎥 Incoming video track received: {track.kind}")
                # Start consuming the track frames to extract MediaPipe features
                asyncio.create_task(session.consume_video_track(track))
        
        # Set remote description (offer)
        offer = RTCSessionDescription(sdp=offer_sdp, type=offer_type)
        await pc.setRemoteDescription(offer)
        
        # Create answer
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        
        logger.info(f"✅ Created answer for session: {session_id}")

        await session.register_repository_session()
        
        return web.json_response({
            'sdp': pc.localDescription.sdp,
            'type': pc.localDescription.type
        })
        
    except Exception as e:
        logger.error(f"Error handling offer: {e}", exc_info=True)
        return web.json_response(
            {'error': str(e)},
            status=500
        )


async def handle_ice_candidate(request):
    """Handle ICE candidate from client"""
    try:
        params = await request.json()
        session_id = params.get('sessionId')
        candidate = params.get('candidate')
        
        if not session_id or not candidate:
            return web.json_response(
                {'error': 'Missing required parameters'},
                status=400
            )
        
        pc = peer_connections.get(session_id)
        if not pc:
            return web.json_response(
                {'error': 'Session not found'},
                status=404
            )
        
        # Some browsers trickle ICE candidates after the initial SDP.
        # Add them to aiortc so long-running connections don't fail after a couple seconds.
        if candidate == 'end-of-candidates' or candidate is None:
            await pc.addIceCandidate(None)
            logger.debug(f"🧊 ICE completed for session: {session_id}")
            return web.json_response({'status': 'ok'})

        candidate_sdp = candidate.get('candidate')
        if not candidate_sdp:
            return web.json_response({'error': 'Missing candidate SDP'}, status=400)

        try:
            parsed = ice_candidate.Candidate.from_sdp(candidate_sdp)
        except Exception as parse_err:
            logger.error(f"Failed to parse ICE candidate: {parse_err}")
            return web.json_response({'error': f'Invalid ICE candidate: {parse_err}'}, status=400)

        rtc_candidate = RTCIceCandidate(
            foundation=parsed.foundation,
            component=parsed.component,
            protocol=getattr(parsed, "transport", None) or getattr(parsed, "protocol", None),
            priority=parsed.priority,
            ip=parsed.host,
            port=parsed.port,
            type=parsed.type,
            tcpType=getattr(parsed, 'tcptype', None),
            relatedAddress=getattr(parsed, 'raddr', None) or getattr(parsed, 'relAddr', None),
            relatedPort=getattr(parsed, 'rport', None) or getattr(parsed, 'relPort', None),
            sdpMid=candidate.get('sdpMid'),
            sdpMLineIndex=candidate.get('sdpMLineIndex')
        )

        await pc.addIceCandidate(rtc_candidate)
        logger.debug(f"🧊 ICE candidate added for session: {session_id}")

        return web.json_response({'status': 'ok'})
        
    except Exception as e:
        logger.error(f"Error handling ICE candidate: {e}", exc_info=True)
        return web.json_response(
            {'error': str(e)},
            status=500
        )


async def cleanup_session(session_id: str):
    """Clean up session resources"""
    import traceback
    logger.info(f"🧹 cleanup_session called for: {session_id}")
    logger.info(f"📍 Call stack: {''.join(traceback.format_stack()[-4:-1])}")
    
    try:
        # remove both connection and session object if present
        pc = peer_connections.pop(session_id, None)
        session = sessions.pop(session_id, None)
        if session and session.profile_key:
            mapped_id = active_profile_sessions.get(session.profile_key)
            if mapped_id == session_id:
                active_profile_sessions.pop(session.profile_key, None)
        if session:
            await session.finalize_repository()
        if pc:
            await pc.close()
            logger.info(f"🧹 Cleaned up session: {session_id}")
    except Exception as e:
        logger.error(f"Error cleaning up session: {e}")


async def handle_stop_session(request):
    """Explicitly stop and finalize a session."""
    try:
        params = await request.json()
        session_id = params.get('sessionId')

        if not session_id:
            return web.json_response(
                {'error': 'Missing sessionId'},
                status=400
            )

        logger.info(f"🛑 Explicit stop requested for session: {session_id}")
        await cleanup_session(session_id)

        return web.json_response({'status': 'ok', 'message': 'Session stopped'})

    except Exception as e:
        logger.error(f"Error stopping session: {e}", exc_info=True)
        return web.json_response(
            {'error': str(e)},
            status=500
        )


async def handle_set_thresholds(request):
    """Update calibration data for an active session."""
    try:
        params = await request.json()
        session_id = params.get('sessionId')
        thresholds = params.get('thresholds')
        calibration = params.get('calibration')  # New: full calibration data

        if not session_id:
            return web.json_response({'error': 'Missing sessionId'}, status=400)

        session = sessions.get(session_id)
        if not session:
            return web.json_response({'error': 'Session not found'}, status=404)

        # Prefer full calibration data if provided, fallback to thresholds
        if calibration:
            # Extract reference points from calibration
            reference_points = {
                'neutral': calibration.get('neutral'),
                'happy': calibration.get('happy'),
                'sad': calibration.get('sad')
            }
            session.predictor.set_calibration(reference_points)
            session.latest_calibration = reference_points
            logger.info(f"Updated calibration for session {session_id}: {reference_points}")
        elif thresholds:
            # Backward compatibility: just set thresholds
            session.predictor.set_thresholds(thresholds)
            logger.info(f"Updated thresholds for session {session_id}: {thresholds}")
        else:
            return web.json_response({'error': 'Missing calibration or thresholds'}, status=400)

        return web.json_response({'status': 'ok'})
    except Exception as e:
        logger.error(f"Error in set-thresholds: {e}", exc_info=True)
        return web.json_response({'error': str(e)}, status=500)


async def health_check(request):
    """Health check endpoint"""
    return web.json_response({
        'status': 'healthy',
        'active_sessions': len(peer_connections),
        'model_paths_configured': model_dir_global is not None and pca_path_global is not None,
        'model_dir': model_dir_global,
        'pca_path': pca_path_global,
        'voice_pca_path': voice_pca_path_global,
        'voice_models_dir': voice_models_dir_global
    })


async def handle_adaptive_status(request):
    """Return adaptive normalizer statistics for a session.

    Query params:
      sessionId  – required
      detail=1   – include per-feature mean and std arrays
    """
    session_id = request.rel_url.query.get('sessionId')
    if not session_id:
        return web.json_response({'error': 'Missing sessionId'}, status=400)

    session = sessions.get(session_id)
    if not session:
        return web.json_response({'error': 'Session not found'}, status=404)

    detail = request.rel_url.query.get('detail', '0') == '1'
    out = {}

    face_norm = session.predictor.face_pca_normalizer
    stats = face_norm.get_stats()
    if not detail:
        stats.pop('feature_mean', None)
        stats.pop('feature_std', None)
    out['face'] = stats

    vp = session.voice_predictor
    if vp is not None and vp._raw_normalizer is not None:
        vstats = vp._raw_normalizer.get_stats()
        if not detail:
            vstats.pop('feature_mean', None)
            vstats.pop('feature_std', None)
        out['voice'] = vstats
    else:
        out['voice'] = {'status': 'not yet initialised'}

    return web.json_response(out)


async def handle_adaptive_reset(request):
    """Reset one or both adaptive normalizers for a session to broad priors.

    JSON body:
      { "sessionId": "...",
        "target": "face" | "voice" | "all",   # default: "all"
        "alpha": 0.05,
        "init_std": 1.0
      }
    """
    try:
        params = await request.json()
    except Exception:
        return web.json_response({'error': 'Invalid JSON body'}, status=400)

    session_id = params.get('sessionId')
    if not session_id:
        return web.json_response({'error': 'Missing sessionId'}, status=400)

    session = sessions.get(session_id)
    if not session:
        return web.json_response({'error': 'Session not found'}, status=404)

    target = params.get('target', 'all')
    alpha = float(params.get('alpha', 0.05))
    init_std = float(params.get('init_std', 1.0))
    reset_targets = []

    if target in ('face', 'all'):
        norm = session.predictor.face_pca_normalizer
        norm.alpha = alpha
        norm.reset(init_std=init_std)
        reset_targets.append('face')

    if target in ('voice', 'all'):
        vp = session.voice_predictor
        if vp is not None and vp._raw_normalizer is not None:
            vp._raw_normalizer.alpha = alpha
            vp._raw_normalizer.reset(init_std=init_std)
            # Re-seed from scaler so it starts well-calibrated
            if vp._scaler is not None:
                try:
                    vp._raw_normalizer.initialize_from_scaler(vp._scaler)
                except Exception:
                    pass
            reset_targets.append('voice')

    if not reset_targets:
        return web.json_response({'warning': 'No normalizers were active — nothing reset'}, status=200)

    return web.json_response({'reset': reset_targets, 'alpha': alpha, 'init_std': init_std})


async def handle_pca_loadings(request):
    """Return PCA component loadings and top contributing landmarks."""
    try:
        if model_dir_global is None or pca_path_global is None:
            return web.json_response({'error': 'Model paths not configured'}, status=500)

        params = request.rel_url.query
        top_k = int(params.get('top_k', 20))

        # Create temporary predictor instance for PCA loading info
        temp_predictor = EmotionPredictor10PCA(model_dir=model_dir_global, pca_path=pca_path_global)
        summary = temp_predictor.get_pca_loadings(top_k=top_k)

        # Attempt to enrich summary with annotated mapping if available
        try:
            mapping_path = Path('pca_newbuild/pca_component_mapping_annotated.json')
            if mapping_path.exists():
                with mapping_path.open('r', encoding='utf8') as fh:
                    annotated = json.load(fh)
                # annotated keys are like PC1, PC2... map to components list
                for comp in summary.get('components', []):
                    key = f"PC{comp['component'] + 1}"
                    ann = annotated.get(key)
                    if ann:
                        # gather cluster labels and a small summary
                        labels = [entry.get('cluster_label') for entry in ann if entry.get('cluster_label')]
                        # most common label
                        if labels:
                            from collections import Counter
                            most = Counter(labels).most_common(1)[0][0]
                            comp['label'] = most
                        # also attach the raw annotated entries for UI detail
                        comp['annotated'] = ann
        except Exception as e:
            logger.debug(f"No annotated mapping available or failed to load: {e}")

        return web.json_response(summary)
    except Exception as e:
        logger.error(f"Error handling pca loadings: {e}", exc_info=True)
        return web.json_response({'error': str(e)}, status=500)


async def on_startup(app):
    """Initialize application on startup"""
    global model_dir_global, pca_path_global, voice_pca_path_global, voice_models_dir_global
    
    logger.info("🚀 Starting WebRTC Emotion Server...")
    
    # Initialize client session for proxying
    app['client_session'] = ClientSession()
    
    # Load emotion prediction model paths
    model_dir_raw = os.getenv('MODEL_DIR', 'just_trained_models')
    pca_path_raw = os.getenv('PCA_PATH', 'pca_newbuild/pca_transformers_10comp_reconstructed.joblib')
    voice_pca_raw = os.getenv('VOICE_PCA_PATH', 'migration/voice_pca_audio_10.joblib')
    voice_models_raw = os.getenv('VOICE_MODELS_DIR', 'migration/models')

    model_dir_global = resolve_path(model_dir_raw)
    pca_path_global = resolve_path(pca_path_raw)
    voice_pca_path_global = resolve_path(voice_pca_raw)
    voice_models_dir_global = resolve_path(voice_models_raw)
    
    logger.info(f"📦 Model directory: {model_dir_global}")
    logger.info(f"📦 PCA path: {pca_path_global}")
    logger.info(f"🔊 Voice PCA path: {voice_pca_path_global}")
    logger.info(f"🔊 Voice models dir: {voice_models_dir_global}")
    if not Path(pca_path_global).exists():
        logger.error(f"❌ PCA file not found at {pca_path_global}. Set PCA_PATH to a valid location.")
    if not Path(model_dir_global).exists():
        logger.error(f"❌ Model directory not found at {model_dir_global}. Set MODEL_DIR to a valid location.")
    if not Path(voice_pca_path_global).exists():
        logger.error(f"❌ Voice PCA file not found at {voice_pca_path_global}. Set VOICE_PCA_PATH to a valid location.")
    if not Path(voice_models_dir_global).exists():
        logger.error(f"❌ Voice model directory not found at {voice_models_dir_global}. Set VOICE_MODELS_DIR to a valid location.")
    logger.info(f"✅ Server ready - predictors will be created per session with personalized calibration")


async def on_cleanup(app):
    """Cleanup on shutdown"""
    logger.info("🛑 Shutting down server...")
    
    # Close all peer connections
    sessions = list(peer_connections.keys())
    for session_id in sessions:
        await cleanup_session(session_id)
    
    # Close proxy session
    if 'client_session' in app:
        await app['client_session'].close()
    
    logger.info("👋 Server stopped")


async def handle_get_session_config(request):
    """Return the current session config toggles for a session (query param sessionId)."""
    session_id = request.rel_url.query.get('sessionId')
    if not session_id:
        return web.json_response({'error': 'Missing sessionId'}, status=400)

    session = sessions.get(session_id)
    if not session:
        return web.json_response({'error': 'Session not found'}, status=404)

    predictor = getattr(session, 'predictor', None)
    voice = getattr(session, 'voice_predictor', None)

    out = {
        'predictor': {},
        'voice_predictor': {}
    }
    if predictor is not None:
        out['predictor'] = {
            'append_adaptive_features': bool(getattr(predictor, 'append_adaptive_features', False)),
            'replace_with_zscores': bool(getattr(predictor, 'replace_with_zscores', False)),
            'apply_calibration': bool(getattr(predictor, 'apply_calibration', True)),
        }
    if voice is not None:
        out['voice_predictor'] = {
            'apply_calibration': bool(getattr(voice, 'apply_calibration', True)),
            'append_adaptive_adjustment': bool(getattr(voice, 'append_adaptive_adjustment', False)),
            'replace_with_zscores': bool(getattr(voice, 'replace_with_zscores', False)),
        }

    return web.json_response(out)


async def handle_set_session_config(request):
    """Set per-session config toggles.

    JSON body:
      { "sessionId": "...",
        "predictor": { "append_adaptive_features": true, "replace_with_zscores": false, "apply_calibration": true },
        "voice_predictor": { "apply_calibration": true, "append_adaptive_adjustment": false }
      }
    """
    try:
        params = await request.json()
    except Exception:
        return web.json_response({'error': 'Invalid JSON body'}, status=400)

    session_id = params.get('sessionId')
    if not session_id:
        return web.json_response({'error': 'Missing sessionId'}, status=400)

    session = sessions.get(session_id)
    if not session:
        return web.json_response({'error': 'Session not found'}, status=404)

    predictor_cfg = params.get('predictor', {}) or {}
    voice_cfg = params.get('voice_predictor', {}) or {}

    pred = getattr(session, 'predictor', None)
    if pred is not None:
        if 'append_adaptive_features' in predictor_cfg:
            pred.append_adaptive_features = bool(predictor_cfg.get('append_adaptive_features'))
        if 'replace_with_zscores' in predictor_cfg:
            pred.replace_with_zscores = bool(predictor_cfg.get('replace_with_zscores'))
        if 'apply_calibration' in predictor_cfg:
            pred.apply_calibration = bool(predictor_cfg.get('apply_calibration'))

    vp = getattr(session, 'voice_predictor', None)
    if vp is not None:
        if 'append_adaptive_adjustment' in voice_cfg:
            vp.append_adaptive_adjustment = bool(voice_cfg.get('append_adaptive_adjustment'))
        if 'replace_with_zscores' in voice_cfg:
            vp.replace_with_zscores = bool(voice_cfg.get('replace_with_zscores'))
        if 'apply_calibration' in voice_cfg:
            vp.apply_calibration = bool(voice_cfg.get('apply_calibration'))

    return web.json_response({'status': 'ok'})


async def handle_repo_proxy(request):
    """Proxy requests to the repository service."""
    repo_url = os.getenv('REPOSITORY_SERVICE_URL', 'http://repository_service:8001')
    path = request.match_info.get('tail', '')
    url = f"{repo_url}/{path}"
    if request.query_string:
        url += f"?{request.query_string}"
    
    logger.debug(f"🔄 Proxying {request.method} {request.path} -> {url}")
    
    try:
        # Get the global session from the app
        session: ClientSession = request.app['client_session']
        
        # Prepare outgoing headers (drop host to avoid confusion)
        headers = {k: v for k, v in request.headers.items() if k.lower() != 'host'}
        
        async with session.request(
            method=request.method,
            url=url,
            headers=headers,
            data=await request.read(),
            params=request.query,
            timeout=10
        ) as response:
            body = await response.read()
            return web.Response(
                body=body,
                status=response.status,
                headers={k: v for k, v in response.headers.items() if k.lower() not in ('content-encoding', 'transfer-encoding', 'content-length')}
            )
    except Exception as e:
        logger.error(f"❌ Proxy error: {e}")
        return web.json_response({'error': f'Repository proxy failed: {str(e)}'}, status=502)


def create_app():
    """Create and configure the web application"""
    app = web.Application()
    
    # Setup CORS
    cors = aiohttp_cors.setup(app, defaults={
        "*": aiohttp_cors.ResourceOptions(
            allow_credentials=True,
            expose_headers="*",
            allow_headers="*",
            allow_methods="*"
        )
    })
    
    # Add routes
    app.router.add_post('/api/offer', handle_offer)
    app.router.add_post('/api/ice-candidate', handle_ice_candidate)
    app.router.add_post('/api/stop-session', handle_stop_session)
    app.router.add_post('/api/set-thresholds', handle_set_thresholds)
    app.router.add_get('/api/pca-loadings', handle_pca_loadings)
    app.router.add_get('/api/adaptive/status', handle_adaptive_status)
    app.router.add_post('/api/adaptive/reset', handle_adaptive_reset)
    # Session config: get/set per-session experimental toggles
    app.router.add_get('/api/session/config', handle_get_session_config)
    app.router.add_post('/api/session/config', handle_set_session_config)
    app.router.add_get('/api/health', health_check)

    # Configure CORS on all routes
    for route in list(app.router.routes()):
        cors.add(route)
    
    # Repository Proxy (Added AFTER CORS config to avoid "*" method conflicts)
    app.router.add_route('*', '/repo/{tail:.*}', handle_repo_proxy)
    
    # Lifecycle hooks
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    
    return app


def main():
    """Run the server"""
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 8080))
    
    app = create_app()
    
    logger.info(f"🌐 Server starting on {host}:{port}")
    web.run_app(app, host=host, port=port)


if __name__ == '__main__':
    main()
