"""
Emotion Predictor Module for 10-component PCA models
Loads PyTorch models from just_trained_models/ and runs inference on 10 PCA features
"""

import json
import logging
import math
from collections import deque
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import joblib
import warnings
from adaptive_normalizer import AdaptiveNormalizer

logger = logging.getLogger(__name__)


class CNN1D(nn.Module):
    """1D CNN for arousal prediction from PCA features"""
    def __init__(self, input_dim=10):
        super().__init__()
        # Conv layers process 10 input channels (PCA features)
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),  # 10 -> 64
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),  # 64 -> 128
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),  # 128 -> 64
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x shape: (batch, features) -> (batch, features, 1) for conv1d
        x = x.unsqueeze(-1)
        x = self.conv(x)
        x = x.squeeze(-1)
        return self.fc(x)


class LSTM(nn.Module):
    """LSTM for expectation prediction from PCA features"""
    def __init__(self, input_dim=10, hidden_dim=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        # x shape: (batch, features) -> (batch, 1, features)
        x = x.unsqueeze(1)
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


class Transformer(nn.Module):
    """Transformer for valence prediction from PCA features"""
    def __init__(self, input_dim=10, d_model=64, nhead=4, num_layers=2, dim_feedforward=128):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x shape: (batch, features) -> (batch, 1, features)
        x = x.unsqueeze(1)
        x = self.input_projection(x)
        x = self.transformer(x)
        return self.fc(x[:, -1, :])


class EmotionPredictor10PCA:
    """Handles emotion prediction from 10 PCA features using new model format"""
    
    def __init__(self, model_dir='just_trained_models', pca_path='pca_newbuild/pca_transformers_10comp_reconstructed.joblib'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_dir = Path(model_dir)
        
        # Profile-specific thresholds (can be updated per session)
        # sensible defaults: happy >= 60, sad < 40
        self.thresholds = {
            'happyArousal': 60,
            'sadArousal': 40
        }
        
        # Load PCA transformer
        logger.info(f"Loading PCA transformer from {pca_path}...")
        transformers = joblib.load(pca_path)
        self.pca = transformers['pca']
        self.scaler = transformers['scaler']
        
        logger.info(f"PCA: {self.pca.n_features_in_} features → {self.pca.n_components_} components")
        
        # Load models
        self.models = {}
        self.scalers = {}
        
        # Arousal: Transformer (changed from 1D-CNN)
        arousal_checkpoint = torch.load(
            self.model_dir / 'arousal_Transformer.pt',
            map_location=self.device,
            weights_only=False
        )
        self.models['arousal'] = Transformer(input_dim=10).to(self.device)
        self.models['arousal'].load_state_dict(arousal_checkpoint['model_state'])
        self.models['arousal'].eval()
        self.scalers['arousal'] = {
            'pca': arousal_checkpoint['pca_scaler'],
            'emotion': arousal_checkpoint['emotion_scaler']
        }
        logger.info("Loaded arousal model (Transformer)")
        
        # Expectation: Transformer (changed from LSTM)
        expectation_checkpoint = torch.load(
            self.model_dir / 'expectation_Transformer.pt',
            map_location=self.device,
            weights_only=False
        )
        self.models['expectation'] = Transformer(input_dim=10).to(self.device)
        self.models['expectation'].load_state_dict(expectation_checkpoint['model_state'])
        self.models['expectation'].eval()
        self.scalers['expectation'] = {
            'pca': expectation_checkpoint['pca_scaler'],
            'emotion': expectation_checkpoint['emotion_scaler']
        }
        logger.info("Loaded expectation model (Transformer)")
        
        # Valence: Transformer
        valence_checkpoint = torch.load(
            self.model_dir / 'valence_transformer.pt',
            map_location=self.device,
            weights_only=False
        )
        self.models['valence'] = Transformer(input_dim=10).to(self.device)
        self.models['valence'].load_state_dict(valence_checkpoint['model_state'])
        self.models['valence'].eval()
        self.scalers['valence'] = {
            'pca': valence_checkpoint['pca_scaler'],
            'emotion': valence_checkpoint['emotion_scaler']
        }
        logger.info("Loaded valence model (Transformer)")
        
        logger.info(f"All models loaded on {self.device}")

        # Adaptive per-session normalizer for face PCA components.
        # Scores each of the 10 PCA components 0-100 relative to the user's
        # running distribution so the frontend can show relative intensity.
        self.face_pca_normalizer = AdaptiveNormalizer(
            n_features=self.pca.n_components_,
            mode='ewma',
            alpha=0.05,
            init_std=1.0,
        )

        # Experimental toggles (can be set per-session by server)
        # - append_adaptive_features: small perturbation added to model input based on adaptive z-scores
        # - replace_with_zscores: replace PCA-scaled inputs with per-feature z-scores
        # - apply_calibration: whether to apply user calibration adjustments at the end
        self.append_adaptive_features = False
        self.replace_with_zscores = False
        self.apply_calibration = True

        self.smoothing_alpha = 0.35
        self.trend_alpha = 0.2
        self.smoothing_buffers = {
            'arousal': deque(maxlen=25),
            'valence': deque(maxlen=25),
            'expectation': deque(maxlen=25)
        }
        self.smoothing_state = {
            'arousal': {'ema': None, 'trend': 0.0},
            'valence': {'ema': None, 'trend': 0.0},
            'expectation': {'ema': None, 'trend': 0.0}
        }
    
    def features_to_pca(self, features: list) -> np.ndarray:
        """
        Convert raw features (1401 dimensions) to PCA features (10 dimensions)
        
        Args:
            features: List of 1401 values (467 landmarks × 3 coordinates)
            
        Returns:
            Array of 10 PCA components
        """
        if len(features) != 1401:
            raise ValueError(f"Expected 1401 features, got {len(features)}")
        
        # Convert to numpy array
        features_array = np.array(features).reshape(1, -1)
        
        # Apply scaler then PCA (same pipeline as training)
        # Suppress sklearn warning about feature names when transformer was fitted with column names
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            features_scaled = self.scaler.transform(features_array)
        pca_features = self.pca.transform(features_scaled)
        
        return pca_features.flatten()  # Return (10,) array
    
    def predict(self, features: list) -> Dict:
        """
        Predict emotions from raw features
        
        Args:
            features: List of 1401 raw feature values
            
        Returns:
            Dictionary with arousal, valence, expectation scores and emotion label
        """
        # Convert to PCA features
        pca_features = self.features_to_pca(features)
        
        logger.debug(f"Raw features (first 5): {features[:5]}")
        logger.debug(f"PCA features: {pca_features}")

        # Adaptive normalisation: score each PCA component 0-100 vs running user distribution.
        # transform() updates the EWMA priors in-place and returns scores in [0, 100].
        adaptive_pca_scores = self.face_pca_normalizer.transform(
            pca_features.astype(np.float64)
        )

        results = {}
        feature_importance = {}
        
        # Prepare adaptive z-scores (-1..1) from adaptive_pca_scores (0..100)
        adaptive_arr = np.array(adaptive_pca_scores).astype(np.float64)
        adaptive_z = (adaptive_arr - 50.0) / 50.0

        # Run inference for each emotion dimension
        for emotion_name in ['arousal', 'valence', 'expectation']:
            # Scale PCA features using model-specific scaler
            pca_scaler = self.scalers[emotion_name]['pca']
            pca_scaled = pca_scaler.transform(pca_features.reshape(1, -1)).flatten()

            # Build model input according to toggles
            if getattr(self, 'replace_with_zscores', False):
                # Replace model input with adaptive z-scores (experimental)
                model_input = adaptive_z.astype(np.float32)
            elif getattr(self, 'append_adaptive_features', False):
                # Small perturbation based on adaptive z-scores to preserve original scale
                model_input = pca_scaled + (adaptive_z.astype(np.float32) * 0.1)
            else:
                model_input = pca_scaled.astype(np.float32)

            # Run model
            X_tensor = torch.FloatTensor(model_input).unsqueeze(0).to(self.device)

            with torch.no_grad():
                pred_scaled = self.models[emotion_name](X_tensor).cpu().numpy()[0, 0]
            
            # Use the emotion scaler's inverse transform to get 0-100 score
            emotion_scaler = self.scalers[emotion_name]['emotion']
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                # Compute raw inverse-mapped score
                score_raw = emotion_scaler.inverse_transform([[pred_scaled]])[0, 0]

                # Try to determine the mapping for the scaler by probing 0 and 1
                # If inverse_transform of 0/1 yields meaningful bounds we can
                # linearly map pred_scaled into 0-100 using those bounds.
                try:
                    low_bound = float(emotion_scaler.inverse_transform([[0.0]])[0, 0])
                    high_bound = float(emotion_scaler.inverse_transform([[1.0]])[0, 0])
                except Exception:
                    low_bound, high_bound = None, None

                # If we have valid bounds and they are different, map pred_scaled->0..100
                if low_bound is not None and high_bound is not None and (high_bound - low_bound) != 0:
                    # Compute percentage based on pred_scaled mapped via scaler's 0..1 anchors
                    try:
                        pct = (pred_scaled - 0.0) / (1.0 - 0.0) * 100.0
                        # But better: use score_raw relative to low/high
                        pct = (score_raw - low_bound) / (high_bound - low_bound) * 100.0
                    except Exception:
                        pct = score_raw

                    score = float(np.clip(pct, 0, 100))
                else:
                    # Fallback to the raw inverse transformed value
                    score = float(score_raw)

            # Clip to valid 0-100 range and apply heuristic for very small scores
            if not np.isfinite(score):
                score = 0.0
            
            # SPECIAL HANDLING: If inverse_transform gives us a very small value but pred_scaled is large,
            # it means the scaler doesn't know how to map it properly.
            # In this case, treat pred_scaled as already being in a reasonable range.
            if score <= 5.0:
                if abs(pred_scaled) <= 1.0:
                    # Model outputs 0-1 range, scale to 0-100
                    scaled = pred_scaled * 100.0
                    logger.info(f"{emotion_name}: Scaling 0-1 range {pred_scaled:.3f} -> {scaled:.2f}")
                    score = float(np.clip(scaled, 0, 100))
                else:
                    # Model outputs values > 1, likely already on 0-100 scale or similar
                    # Just use pred_scaled directly with clipping
                    score = float(np.clip(pred_scaled, 0, 100))
                    logger.info(f"{emotion_name}: Using pred_scaled directly {pred_scaled:.3f} -> {score:.2f}")
            else:
                # Score is already in reasonable range
                score = float(np.clip(score, 0, 100))
            
            results[emotion_name] = score
            
            # Track PCA feature contributions (absolute scaled values indicate importance)
            pca_contributions = [(i, abs(pca_scaled[i])) for i in range(len(pca_scaled))]
            pca_contributions.sort(key=lambda x: x[1], reverse=True)
            feature_importance[emotion_name] = [
                {'component': int(idx), 'contribution': float(val)} 
                for idx, val in pca_contributions[:5]  # Top 5
            ]
            
            logger.info(f"{emotion_name} = {score:.2f} (raw: {pred_scaled:.3f})")
        
        # Get raw results
        raw_arousal = results['arousal']
        raw_valence = results['valence']
        raw_expectation = results['expectation']
        
        # Apply calibration adjustment if available and enabled
        if getattr(self, 'apply_calibration', True):
            adjusted = self.adjust_with_calibration(results)
        else:
            adjusted = results
        adjusted = self.apply_pca_signature_boost(adjusted, feature_importance)
        adjusted = self.smooth_scores(adjusted)
        arousal = adjusted['arousal']
        valence = adjusted['valence']
        expectation = adjusted['expectation']
        
        # Determine emotion label based on adjusted values
        emotion, confidence = self.classify_emotion(arousal, valence, expectation)
        
        return {
            'arousal': arousal,
            'valence': valence,
            'expectation': expectation,
            'emotion': emotion,
            'confidence': confidence,
            'feature_importance': feature_importance,
            'raw_scores': {
                'arousal': raw_arousal,
                'valence': raw_valence,
                'expectation': raw_expectation
            },
            'adaptive_pca_scores': adaptive_pca_scores.tolist(),
            'adaptive_n_samples': self.face_pca_normalizer.n_samples,
        }
    
    def set_calibration(self, calibration_data: dict):
        """
        Set user's calibration reference points for personalized emotion detection
        
        Args:
            calibration_data: Dict with 'neutral', 'happy', 'sad' reference points
                             Each contains {arousal, valence, expectation} averages
        """
        self.calibration = calibration_data or {}
        
        # Extract reference points
        self.neutral_ref = self.calibration.get('neutral')
        self.happy_ref = self.calibration.get('happy')
        self.sad_ref = self.calibration.get('sad')

        # Cache PCA signatures for similarity boosting
        self.neutral_signature = (self.neutral_ref or {}).get('pcaSignature')
        self.happy_signature = (self.happy_ref or {}).get('pcaSignature')
        self.sad_signature = (self.sad_ref or {}).get('pcaSignature')

        for dimension in self.smoothing_state:
            self.smoothing_state[dimension]['ema'] = None
            self.smoothing_state[dimension]['trend'] = 0.0
            self.smoothing_buffers[dimension].clear()
        
        # Update thresholds for backward compatibility
        if self.happy_ref and self.sad_ref:
            self.thresholds['happyArousal'] = self.happy_ref.get('arousal', 60)
            self.thresholds['sadArousal'] = self.sad_ref.get('arousal', 40)
        
        logger.info(f"Calibration set: Neutral={self.neutral_ref}, Happy={self.happy_ref}, Sad={self.sad_ref}")
    
    def adjust_with_calibration(self, raw_scores: dict) -> dict:
        """
        Adjust raw emotion scores using calibration reference points
        Normalizes predictions to user's personal emotional range
        
        Args:
            raw_scores: Dict with 'arousal', 'valence', 'expectation' raw values
        
        Returns:
            Dict with adjusted scores
        """
        if not hasattr(self, 'neutral_ref') or not self.neutral_ref:
            # No calibration, return raw scores
            return raw_scores
        
        adjusted = {}
        
        for emotion in ['arousal', 'valence', 'expectation']:
            raw_val = raw_scores[emotion]
            
            # Get calibrated reference points
            neutral_val = self.neutral_ref.get(emotion, 50)
            happy_val = self.happy_ref.get(emotion, 75) if self.happy_ref else neutral_val + 25
            sad_val = self.sad_ref.get(emotion, 25) if self.sad_ref else neutral_val - 25
            
            # Normalize based on where current value sits relative to calibrated range
            if raw_val >= neutral_val:
                # Above neutral: map to 50-100 scale
                if happy_val > neutral_val:
                    # Normalize: (raw - neutral) / (happy - neutral) * 50 + 50
                    normalized = ((raw_val - neutral_val) / (happy_val - neutral_val)) * 50.0 + 50.0
                else:
                    normalized = 50.0
            else:
                # Below neutral: map to 0-50 scale
                if neutral_val > sad_val:
                    # Normalize: (raw - sad) / (neutral - sad) * 50
                    normalized = ((raw_val - sad_val) / (neutral_val - sad_val)) * 50.0
                else:
                    normalized = 50.0
            
            adjusted[emotion] = float(np.clip(normalized, 0, 100))
        
        return adjusted

    def apply_pca_signature_boost(self, scores: dict, feature_importance: dict) -> dict:
        """Boost or suppress scores based on PCA signature similarity to calibrated states."""
        has_signatures = any(
            getattr(self, attr, None)
            for attr in ['happy_signature', 'sad_signature', 'neutral_signature']
        )
        if not has_signatures or not feature_importance:
            return scores

        updated = dict(scores)
        scales = {'arousal': 25.0, 'valence': 18.0, 'expectation': 12.0}

        for dimension, scale in scales.items():
            current_importance = feature_importance.get(dimension)
            if not current_importance:
                continue

            neutral_sig = (getattr(self, 'neutral_signature', None) or {}).get(dimension)
            happy_sig = (getattr(self, 'happy_signature', None) or {}).get(dimension)
            sad_sig = (getattr(self, 'sad_signature', None) or {}).get(dimension)

            neutral_sim = self.signature_similarity(current_importance, neutral_sig)
            happy_sim = self.signature_similarity(current_importance, happy_sig)
            sad_sim = self.signature_similarity(current_importance, sad_sig)

            if neutral_sim == happy_sim == sad_sim == 0.0:
                continue

            boost = max(0.0, happy_sim - neutral_sim) * scale
            suppression = max(0.0, sad_sim - neutral_sim) * (scale * 0.8)

            base_value = updated.get(dimension)
            if base_value is None:
                continue

            updated[dimension] = float(np.clip(base_value + boost - suppression, 0, 100))

        return updated

    def smooth_scores(self, scores: dict) -> dict:
        """Stabilize predictions using EMA + trend and trimmed mean outlier rejection."""
        smoothed = dict(scores)

        for dimension in ['arousal', 'valence', 'expectation']:
            value = scores.get(dimension)
            if value is None:
                continue

            value = float(np.clip(value, 0, 100))
            buffer = self.smoothing_buffers[dimension]
            buffer.append(value)

            baseline = self._trimmed_mean(buffer) if len(buffer) >= 4 else value
            state = self.smoothing_state[dimension]

            if state['ema'] is None:
                state['ema'] = baseline
                state['trend'] = 0.0
                smoothed_value = baseline
            else:
                ema = state['ema'] + self.smoothing_alpha * (baseline - state['ema'])
                trend = (1 - self.trend_alpha) * state['trend'] + self.trend_alpha * (ema - state['ema'])
                state['ema'] = ema
                state['trend'] = trend
                smoothed_value = ema + trend

            smoothed[dimension] = float(np.clip(smoothed_value, 0, 100))

        return smoothed

    def signature_similarity(self, importance_list, signature_list) -> float:
        if not importance_list or not signature_list:
            return 0.0

        current_vec = self._vector_from_importance(importance_list)
        reference_vec = self._vector_from_signature(signature_list)

        if not current_vec or not reference_vec:
            return 0.0

        return self._cosine_similarity(current_vec, reference_vec)

    def _vector_from_importance(self, importance_list):
        contributions = {}
        total = 0.0
        for item in importance_list:
            component = item.get('component')
            contribution = item.get('contribution')
            try:
                component = int(component)
                value = float(contribution)
            except (TypeError, ValueError):
                continue

            if not np.isfinite(value) or value <= 0:
                continue

            contributions[component] = contributions.get(component, 0.0) + value
            total += value

        if total <= 0:
            return {}

        return {comp: weight / total for comp, weight in contributions.items()}

    def _vector_from_signature(self, signature_list):
        contributions = {}
        total = 0.0
        for item in signature_list:
            component = item.get('component')
            weight = item.get('weight')
            try:
                component = int(component)
                value = float(weight)
            except (TypeError, ValueError):
                continue

            if not np.isfinite(value) or value <= 0:
                continue

            contributions[component] = contributions.get(component, 0.0) + value
            total += value

        if total <= 0:
            return {}

        return {comp: weight / total for comp, weight in contributions.items()}

    def _cosine_similarity(self, vec_a, vec_b):
        if not vec_a or not vec_b:
            return 0.0

        keys = set(vec_a.keys()) | set(vec_b.keys())
        dot = sum(vec_a.get(k, 0.0) * vec_b.get(k, 0.0) for k in keys)
        norm_a = math.sqrt(sum(val * val for val in vec_a.values()))
        norm_b = math.sqrt(sum(val * val for val in vec_b.values()))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)

    def _trimmed_mean(self, values):
        ordered = sorted(values)
        trim = max(1, int(len(ordered) * 0.15))
        trimmed = ordered[trim:-trim] if len(ordered) > trim * 2 else ordered
        return float(sum(trimmed) / len(trimmed)) if trimmed else float(sum(ordered) / len(ordered))
    
    def set_thresholds(self, thresholds: dict):
        """
        Legacy method for backward compatibility
        Use set_calibration() instead for full calibration support
        """
        if thresholds:
            happy = thresholds.get('happyArousal')
            sad = thresholds.get('sadArousal')

            try:
                if happy is not None:
                    self.thresholds['happyArousal'] = float(happy)
                if sad is not None:
                    self.thresholds['sadArousal'] = float(sad)
            except Exception:
                logger.warning('Received non-numeric thresholds')

        logger.info(f"Updated thresholds: Happy≥{self.thresholds['happyArousal']}, Sad<{self.thresholds['sadArousal']}")
    
    def classify_emotion(self, arousal: float, valence: float, expectation: float) -> tuple:
        """
        Classify emotion based on arousal relative to calibrated neutral point
        If arousal is stable around neutral -> Neutral
        If arousal goes up even slightly -> Happy  
        If arousal goes down slightly -> Sad
        
        Returns:
            (emotion_label, confidence)
        """
        # Force explicit rules when scores hit extreme regions
        if arousal >= 85:
            return 'Happy', 0.97
        if abs(valence - 50) <= 2 and abs(expectation - 50) <= 2:
            return 'Sad', 0.9

        # Use calibration if available
        if hasattr(self, 'neutral_ref') and self.neutral_ref:
            neutral_arousal = self.neutral_ref.get('arousal', 50)
            
            # Define a small tolerance zone around neutral (±3 points)
            neutral_tolerance = 3
            
            if arousal > neutral_arousal + neutral_tolerance:
                confidence = min(0.95, 0.75 + (abs(arousal - neutral_arousal) / 100))
                return 'Happy', confidence
            elif arousal < neutral_arousal - neutral_tolerance:
                confidence = min(0.95, 0.75 + (abs(arousal - neutral_arousal) / 100))
                return 'Sad', confidence
            else:
                return 'Neutral', 0.90
        else:
            happy_threshold = self.thresholds['happyArousal'] if self.thresholds['happyArousal'] is not None else 60
            sad_threshold = self.thresholds['sadArousal'] if self.thresholds['sadArousal'] is not None else 40
            
            if arousal >= happy_threshold:
                return 'Happy', 0.95
            elif arousal < sad_threshold:
                return 'Sad', 0.90
            else:
                return 'Neutral', 0.85

    def get_pca_loadings(self, top_k: int = 20):
        """
        Return PCA loadings summarized per component with top contributing landmarks.

        Returns a dict with:
          - n_components
          - n_features
          - n_landmarks
          - components: list of {component:int, top_landmarks:[{landmark, weight, weight_pct}]}
        """
        comps = getattr(self.pca, 'components_', None)
        if comps is None:
            raise RuntimeError('PCA components not available')

        n_components, n_features = comps.shape
        # assume features are organized as (landmark0_x, landmark0_y, landmark0_z, landmark1_x, ...)
        n_landmarks = n_features // 3

        components_summary = []
        for i in range(n_components):
            comp = comps[i]
            # compute per-landmark absolute weight by summing abs of x,y,z weights
            weights = np.abs(comp.reshape(-1, 3)).sum(axis=1)
            total = float(weights.sum()) if weights.sum() != 0 else 1.0

            # top landmarks
            idxs = np.argsort(-weights)[:top_k]
            top = []
            for idx in idxs:
                top.append({
                    'landmark': int(idx),
                    'weight': float(weights[idx]),
                    'weight_pct': float((weights[idx] / total) * 100.0)
                })

            components_summary.append({
                'component': int(i),
                'top_landmarks': top
            })

        return {
            'n_components': int(n_components),
            'n_features': int(n_features),
            'n_landmarks': int(n_landmarks),
            'components': components_summary
        }
