"""
Emotion Predictor Module
Loads PyTorch models and runs inference on EEG features
"""

import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import joblib

logger = logging.getLogger(__name__)


class SimpleEmotionNet(nn.Module):
    """Feedforward network: PCA features → Emotion score"""
    
    def __init__(self, input_dim=5):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    
    def forward(self, x):
        return self.network(x)


class EmotionPredictor:
    """Handles emotion prediction from EEG features"""
    
    def __init__(self, model_dir='emotion_models_real', pca_path='pca_transformers.joblib'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_dir = Path(model_dir)
        
        # Profile-specific thresholds (can be updated per session)
        self.thresholds = {
            'happyArousal': 90,
            'sadArousal': 88
        }
        
        # Load PCA transformer
        logger.info(f"Loading PCA transformer from {pca_path}...")
        transformers = joblib.load(pca_path)
        self.pca = transformers['pca']
        self.scaler = transformers['scaler']
        
        logger.info(f"PCA: {self.pca.n_features_in_} features → {self.pca.n_components_} components")
        
        # Load models and metadata
        self.models = {}
        self.metas = {}
        
        for emotion_name in ['arousal', 'valence', 'expectation']:
            # Load metadata
            meta_path = self.model_dir / f"{emotion_name}_meta.json"
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            
            # Load model
            model = SimpleEmotionNet(input_dim=5).to(self.device)
            model_path = self.model_dir / f"best_{emotion_name}_model.pt"
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.eval()
            
            self.models[emotion_name] = model
            self.metas[emotion_name] = meta
            
            logger.info(f"Loaded {emotion_name} model (val_loss={meta['best_val_loss']:.4f})")
        
        logger.info(f"All models loaded on {self.device}")
    
    def features_to_pca(self, features: list) -> np.ndarray:
        """
        Convert raw EEG features (1401 dimensions) to PCA features (5 dimensions)
        
        Args:
            features: List of 1401 values (467 landmarks × 3 coordinates)
            
        Returns:
            Array of 5 PCA components
        """
        if len(features) != 1401:
            raise ValueError(f"Expected 1401 features, got {len(features)}")
        
        # Convert to numpy array
        features_array = np.array(features).reshape(1, -1)
        
        # Apply scaler then PCA (same pipeline as training)
        features_scaled = self.scaler.transform(features_array)
        pca_features = self.pca.transform(features_scaled)
        
        return pca_features.flatten()  # Return (5,) array
    
    def predict(self, features: list) -> Dict:
        """
        Predict emotions from raw EEG features
        
        Args:
            features: List of 1401 raw feature values
            
        Returns:
            Dictionary with arousal, valence, expectation scores and emotion label
        """
        # Convert to PCA features
        pca_features = self.features_to_pca(features)
        
        results = {}
        
        # Run inference for each emotion dimension
        for emotion_name in ['arousal', 'valence', 'expectation']:
            meta = self.metas[emotion_name]
            model = self.models[emotion_name]
            
            # Normalize PCA features using saved scaler
            pca_scaler_info = meta['pca_scaler']
            pca_min = np.array(pca_scaler_info['min'])
            pca_max = np.array(pca_scaler_info['max'])
            pca_normalized = (pca_features - pca_min) / (pca_max - pca_min)
            
            # Run model
            X_tensor = torch.FloatTensor(pca_normalized).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                pred_scaled = model(X_tensor).cpu().numpy()[0, 0]
            
            # Convert to 0-100 scale
            score = pred_scaled * 100
            results[emotion_name] = np.clip(score, 0, 100)
        
        # Determine emotion label based on rules
        arousal = results['arousal']
        valence = results['valence']
        expectation = results['expectation']
        
        emotion, confidence = self.classify_emotion(arousal, valence, expectation)
        
        return {
            'arousal': arousal,
            'valence': valence,
            'expectation': expectation,
            'emotion': emotion,
            'confidence': confidence
        }
    
    def set_thresholds(self, thresholds: dict):
        """
        Update personalized emotion classification thresholds
        
        Args:
            thresholds: Dict with keys 'happyArousal' and 'sadArousal'
        """
        if 'happyArousal' in thresholds:
            self.thresholds['happyArousal'] = thresholds['happyArousal']
        if 'sadArousal' in thresholds:
            self.thresholds['sadArousal'] = thresholds['sadArousal']
        
        logger.info(f"Updated thresholds: Happy≥{self.thresholds['happyArousal']}, Sad<{self.thresholds['sadArousal']}")
    
    def classify_emotion(self, arousal: float, valence: float, expectation: float) -> tuple:
        """
        Classify emotion based on dimensional scores using personalized thresholds
        
        Returns:
            (emotion_label, confidence)
        """
        # Use personalized thresholds
        happy_threshold = self.thresholds['happyArousal']
        sad_threshold = self.thresholds['sadArousal']
        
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
