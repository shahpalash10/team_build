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

from aiohttp import web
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

    async def add_prediction(self, prediction: Dict):
        if not self.enabled:
            return

        self.buffer.append(prediction)
        emotion = prediction.get('emotion', 'Neutral')
        self.emotion_counts[emotion] += 1

        if (time.monotonic() - self.last_flush) >= self.flush_interval:
            await self.flush()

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
        self.repo_client = repository_client
        self.profile_metadata.setdefault('userId', f"anonymous_{session_id}")
        self.profile_metadata.setdefault('name', 'Anonymous')
        self.profile_metadata.setdefault('profileId', self.profile_metadata.get('userId'))
        self.completed = False  # Track if session has been finalized
        self.registered = False  # Track if session has been registered with repository
        self.video_task: Optional[asyncio.Task] = None
        self.face_frame_count = 0
        
        # Create a dedicated predictor instance for THIS session
        logger.info(f"🔧 Creating predictor instance for session {session_id}")
        self.predictor = EmotionPredictor10PCA(model_dir=model_dir, pca_path=pca_path)

        # Voice predictor (optional)
        try:
            if voice_pca_path and voice_models_dir:
                self.voice_predictor = VoicePredictor(pca_path=voice_pca_path, models_dir=voice_models_dir)
            else:
                self.voice_predictor = get_default_voice_predictor()
            logger.info(f"🔊 Voice predictor ready for session {session_id}")
        except Exception as e:
            logger.error(f"❌ Failed to initialize voice predictor: {e}")
            self.voice_predictor = None
        
        # Apply personalized calibration if provided
        if profile_calibration:
            logger.info(f"🎯 Applying calibration to session {session_id}: {profile_calibration}")
            self.predictor.set_calibration(profile_calibration)
            voice_cal = extract_voice_calibration(profile_calibration)
            if voice_cal and self.voice_predictor:
                self.voice_predictor.set_calibration(voice_cal)
                logger.info(f"🔊 Applied voice calibration for session {session_id}")
        elif profile_thresholds:
            # Legacy threshold support
            logger.info(f"🎯 Applying legacy thresholds to session {session_id}")
            self.predictor.set_thresholds(profile_thresholds)

    async def start_video_consumer(self, track):
        """Consume video frames, extract face landmarks with MediaPipe, run predictions."""
        import mediapipe as mp
        from aiortc.mediastreams import MediaStreamError
        import av
        import numpy as np
        
        logger.info(f"🎥 Starting video consumer for session {self.session_id}, track kind: {track.kind}")
        
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,  # False = 467 landmarks (1401 features), True = 478 landmarks (1434 features)
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        logger.info("FaceMesh configured for 467 landmarks (expects 1401 features)")

        consecutive_errors = 0
        max_consecutive_errors = 5
        logged_truncate_warning = False

        try:
            while True:
                try:
                    frame = await track.recv()
                    consecutive_errors = 0  # Reset on successful receive
                    self.face_frame_count += 1
                    
                    if self.face_frame_count % 30 == 0:
                        logger.info(f"📹 Face frames received: {self.face_frame_count}")
                    
                    # Convert RTCVideoFrame to numpy array
                    img = frame.to_ndarray(format="bgr24")
                    rgb = img[:, :, ::-1]  # BGR to RGB
                    h, w = rgb.shape[:2]
                    
                    # Run MediaPipe FaceMesh
                    results = face_mesh.process(rgb)
                    
                    if not results.multi_face_landmarks:
                        continue
                    
                    # Extract first face
                    landmarks = results.multi_face_landmarks[0]
                    features = []
                    for lm in landmarks.landmark:
                        features.extend([lm.x, lm.y, lm.z])
                    total_features = len(features)
                    
                    # Diagnostic: Check landmark variance to detect if face is actually moving
                    if self.face_frame_count % 100 == 0:
                        feature_array = np.array(features)
                        logger.info(f"🔍 Landmark stats - mean: {feature_array.mean():.3f}, std: {feature_array.std():.3f}, min: {feature_array.min():.3f}, max: {feature_array.max():.3f}")
                        # Check x/y spread (should be 0-1 range, face should use significant portion)
                        x_coords = [features[i] for i in range(0, len(features), 3)]
                        y_coords = [features[i+1] for i in range(0, len(features), 3)]
                        x_range = max(x_coords) - min(x_coords)
                        y_range = max(y_coords) - min(y_coords)
                        logger.info(f"🔍 Face coverage - X range: {x_range:.3f}, Y range: {y_range:.3f} (should be ~0.3-0.5 for good face detection)")

                    # Defensive: if refine_landmarks somehow yields 478 points (1434 features), trim to 1401 to match model
                    if total_features > 1401:
                        if not logged_truncate_warning:
                            logger.warning(f"⚠️ Received {total_features} features; trimming to 1401 (refine_landmarks likely still True)")
                            logged_truncate_warning = True
                        features = features[:1401]
                    elif total_features < 1401:
                        logger.warning(f"⚠️ Expected 1401 features, got {total_features}")
                        continue
                    
                    # Run prediction
                    prediction = self.predictor.predict(features)
                    
                    # Send prediction back via data channel
                    if self.data_channel and self.data_channel.readyState == 'open':
                        message = {
                            'type': 'prediction',
                            'timestamp': time.time() * 1000,
                            'arousal': float(prediction['arousal']),
                            'valence': float(prediction['valence']),
                            'expectation': float(prediction['expectation']),
                            'emotion': prediction.get('emotion'),
                            'confidence': prediction.get('confidence'),
                            'metadata': {'source': 'face_video'}
                        }
                        self.data_channel.send(json.dumps(message))
                        self.prediction_count += 1
                        
                        if self.prediction_count % 10 == 0:
                            logger.info(f"✅ Face predictions sent: {self.prediction_count}")
                        
                        await self.metrics_aggregator.add_prediction(message)
                        
                except MediaStreamError:
                    logger.info(f"📡 Video track ended for session {self.session_id}")
                    break  # Track ended normally
                except Exception as frame_err:
                    consecutive_errors += 1
                    logger.error(f"❌ Frame processing error ({consecutive_errors}/{max_consecutive_errors}): {frame_err}")
                    if consecutive_errors >= max_consecutive_errors:
                        logger.error(f"💥 Too many consecutive errors, stopping video consumer for session {self.session_id}")
                        break
                    await asyncio.sleep(0.1)  # Small delay to prevent tight loop
                    continue
                    
        except asyncio.CancelledError:
            logger.info(f"🛑 Video consumer cancelled for session {self.session_id}")
        except Exception as e:
            logger.error(f"❌ Video consumer error for session {self.session_id}: {e}", exc_info=True)
        finally:
            face_mesh.close()
            logger.info(f"🎬 Video consumer stopped for session {self.session_id}, total frames: {self.face_frame_count}, predictions: {self.prediction_count}")

    def ensure_video_consumer(self, track):
        """Start video consumer task if not already running."""
        if self.video_task is None or self.video_task.done():
            logger.info(f"🚀 Creating video consumer task for session {self.session_id}")
            self.video_task = asyncio.create_task(self.start_video_consumer(track))
        else:
            logger.debug(f"Video consumer already running for session {self.session_id}")

    async def register_repository_session(self):
        # Only register once - prevent duplicate session creation
        if self.registered:
            logger.debug(f"Session {self.session_id} already registered, skipping")
            return
            
        if not self.repo_client.enabled:
            return

        self.registered = True
        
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
        await self.repo_client.create_session(payload)

    async def finalize_repository(self):
        # Only finalize once - prevent duplicate completion calls
        if self.completed:
            logger.debug(f"Session {self.session_id} already finalized, skipping")
            return
        
        self.completed = True
        
        if self.metrics_aggregator:
            await self.metrics_aggregator.flush()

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
            self.packet_count += 1
            timestamp = packet.get('timestamp')
            features = packet.get('payload')  # 1401-dimensional array
            metadata = packet.get('metadata', {})
            
            if not features or len(features) != 1401:
                logger.error(f"Invalid feature length: {len(features) if features else 0}")
                await self.send_error("Invalid EEG packet: expected 1401 features")
                return
            
            # Run prediction
            import time
            inference_start = time.time()
            
            # Log first few features to check variation
            logger.debug(f"Features sample: [{features[0]:.3f}, {features[1]:.3f}, {features[2]:.3f}, ..., {features[-1]:.3f}]")
            
            prediction = self.predictor.predict(features)
            
            inference_time_ms = (time.time() - inference_start) * 1000
            
            # Send prediction back to client
            response = {
                'type': 'prediction',
                'timestamp': timestamp,
                'arousal': float(prediction['arousal']),
                'valence': float(prediction['valence']),
                'expectation': float(prediction['expectation']),
                'emotion': prediction['emotion'],
                'confidence': float(prediction['confidence']),
                'feature_importance': prediction.get('feature_importance', {}),
                'metadata': {
                    'inference_time_ms': inference_time_ms,
                    'packet_number': self.packet_count,
                    'model_device': str(self.predictor.device)
                }
            }
            
            if self.data_channel and self.data_channel.readyState == 'open':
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

            inference_start = time.time()
            voice_pred = self.voice_predictor.predict_from_pcm(pcm, sample_rate)
            inference_time_ms = (time.time() - inference_start) * 1000

            response = {
                'type': 'voice_prediction',
                'timestamp': timestamp,
                'arousal': float(voice_pred.get('arousal', 0)),
                'valence': float(voice_pred.get('valence', 0)),
                'expectation': float(voice_pred.get('expectation', 0)),
                'metadata': {
                    'inference_time_ms': inference_time_ms,
                    'sample_rate': sample_rate,
                    'packet_number': self.packet_count
                }
            }

            if self.data_channel and self.data_channel.readyState == 'open':
                self.data_channel.send(json.dumps(response))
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
            logger.info(f"🎥 Track received: {track.kind}")
            if track.kind == "video":
                session.ensure_video_consumer(track)
            else:
                logger.info(f"ℹ️ Non-video track ignored: {track.kind}")
        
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
            # Stop video task if running
            if hasattr(session, 'video_task') and session.video_task and not session.video_task.done():
                logger.info(f"🛑 Stopping video task for session {session_id}")
                session.video_task.cancel()
                try:
                    await session.video_task
                except asyncio.CancelledError:
                    pass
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

            # Apply voice calibration if available
            voice_calibration = extract_voice_calibration(calibration)
            if voice_calibration and session.voice_predictor:
                session.voice_predictor.set_calibration(voice_calibration)
                logger.info(f"Updated voice calibration for session {session_id}: {voice_calibration}")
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
    
    logger.info("👋 Server stopped")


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
    app.router.add_get('/api/health', health_check)
    
    # Configure CORS on all routes
    for route in list(app.router.routes()):
        cors.add(route)
    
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
