import io
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import soundfile as sf

from adaptive_normalizer import AdaptiveNormalizer

# Ensure migration utilities and bamboo test MLP are importable
_THIS_DIR = Path(__file__).resolve().parent
_MIGRATION_DIR = _THIS_DIR / "migration"
_ROOT = _THIS_DIR.parent
_BAMBOO = _ROOT / "bamboo"
_TEST_MLP = _BAMBOO / "test_mlp"
for p in (_MIGRATION_DIR, _TEST_MLP):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from alternative_feature_extraction import FastFeatureExtractor  # type: ignore
try:
    from mlp_voice_predictor import MLPVoicePredictor  # type: ignore
except Exception:  # best-effort optional import
    MLPVoicePredictor = None


class VoicePredictor:
    """Lightweight voice predictor using PCA + joblib regressors.

    Expects either raw PCM audio (float32/int16) or pre-extracted raw_features / PCA vector.
    """

    def __init__(
        self,
        pca_path: str = "migration/voice_pca_audio_10.joblib",
        models_dir: str = "migration/models",
    ) -> None:
        self.pca_path = Path(pca_path)
        self.models_dir = Path(models_dir)
        self._scaler = None
        self._pca = None
        self._feature_columns = None
        self._models: Dict[str, object] = {}
        self._extractor: Optional[FastFeatureExtractor] = None
        self._raw_normalizer: Optional[AdaptiveNormalizer] = None
        self.calibration = {}
        self.neutral_ref: Optional[dict] = None
        self.happy_ref: Optional[dict] = None
        self.sad_ref: Optional[dict] = None
        # Experimental toggles (per-session configurable)
        self.append_adaptive_adjustment = False
        self.replace_with_zscores = False
        self.apply_calibration = True
        self._load_pca()

    def _load_pca(self) -> None:
        bundle = joblib.load(self.pca_path)
        self._scaler = bundle.get("scaler")
        self._pca = bundle.get("pca")
        self._feature_columns = bundle.get("feature_columns")

    def _get_extractor(self) -> FastFeatureExtractor:
        if self._extractor is None:
            self._extractor = FastFeatureExtractor()
        return self._extractor

    def _load_model(self, label: str):
        if label in self._models:
            return self._models[label]
        path = self.models_dir / f"audio_power_{label}_model.joblib"
        model_bundle = joblib.load(path)
        model = model_bundle.get("model", model_bundle)
        self._models[label] = model
        return model

    def _raw_features_to_pca(self, raw_features: np.ndarray) -> np.ndarray:
        if self._feature_columns is not None:
            expected = len(self._feature_columns)
            if raw_features.shape[1] != expected:
                raise ValueError(f"Expected {expected} raw features, got {raw_features.shape[1]}")
        scaled = self._scaler.transform(raw_features) if self._scaler is not None else raw_features
        return self._pca.transform(scaled)

    def _get_raw_normalizer(self, n_features: int) -> AdaptiveNormalizer:
        """Return (and lazily create) the per-session voice raw-feature normalizer."""
        if self._raw_normalizer is not None and self._raw_normalizer.n_features == n_features:
            return self._raw_normalizer
        self._raw_normalizer = AdaptiveNormalizer(
            n_features=n_features,
            mode='ewma',
            alpha=0.05,
            init_std=1.0,
        )
        # Seed from the training scaler so scores start well-calibrated
        if self._scaler is not None:
            try:
                self._raw_normalizer.initialize_from_scaler(self._scaler)
            except Exception:
                pass
        return self._raw_normalizer

    def predict_from_pca(self, pca_vec: np.ndarray) -> Dict[str, float]:
        arr = np.asarray(pca_vec, dtype=np.float32).reshape(1, -1)
        if arr.shape[1] != 10:
            raise ValueError(f"Expected 10 PCA values, got {arr.shape[1]}")
        return self._predict(arr)

    def predict_from_raw_features(self, raw_features: np.ndarray) -> Dict[str, float]:
        raw = np.asarray(raw_features, dtype=np.float32)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        pca_arr = self._raw_features_to_pca(raw)
        return self._predict(pca_arr)

    def predict_from_pcm(self, pcm: np.ndarray, sample_rate: int) -> Dict[str, float]:
        """Accept float32/int16 PCM array, write to temp wav, run extractor->PCA->predict."""
        pcm = np.asarray(pcm)
        if pcm.ndim != 1:
            pcm = pcm.flatten()
        # write to bytes
        with io.BytesIO() as buf:
            sf.write(
                buf,
                pcm,
                samplerate=int(sample_rate) if sample_rate else 16000,
                subtype="PCM_16" if pcm.dtype != np.float32 else "FLOAT",
                format="WAV"
            )
            wav_bytes = buf.getvalue()
        return self.predict_from_wav_bytes(wav_bytes)

    def predict_from_wav_bytes(self, wav_bytes: bytes) -> Dict[str, float]:
        extractor = self._get_extractor()
        with tempfile.NamedTemporaryFile(delete=True, suffix=".wav") as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            feats = extractor.extract_features(tmp.name, downsample=True)
        df = feats.select_dtypes(include=[np.number]).copy()
        if "time" in df.columns:
            df = df.drop(columns=["time"])
        # align columns
        if self._feature_columns:
            missing = [c for c in self._feature_columns if c not in df.columns]
            if missing:
                # fill missing with scaler means or zeros
                fill_values = {c: 0.0 for c in missing}
                if hasattr(self._scaler, "mean_") and len(self._scaler.mean_) == len(self._feature_columns):
                    mean_map = {col: float(self._scaler.mean_[idx]) for idx, col in enumerate(self._feature_columns)}
                    fill_values = {c: mean_map.get(c, 0.0) for c in missing}
                for col, val in fill_values.items():
                    df[col] = val
            df = df.reindex(columns=self._feature_columns)
        raw = df.values.astype(np.float32)
        if raw.shape[0] == 0:
            raise ValueError("No frames extracted from audio")

        # Adaptive normalisation: score raw voice features 0-100 vs running user distribution.
        voice_norm = self._get_raw_normalizer(raw.shape[1])
        raw_scores_0_100 = voice_norm.transform(raw.astype(np.float64))  # updates EWMA priors
        feat_names = self._feature_columns if self._feature_columns else [f'f{i}' for i in range(raw.shape[1])]
        adaptive_scores = dict(zip(feat_names, raw_scores_0_100[-1].tolist()))

        pca_arr = self._raw_features_to_pca(raw)
        # use last frame for quick response
        # Build quick result
        result = self._predict(pca_arr[-1:].reshape(1, -1))

        # Optionally apply a small adaptive-based adjustment to predictions (experimental)
        if getattr(self, 'append_adaptive_adjustment', False):
            try:
                last_vec = np.array(raw_scores_0_100[-1]).astype(np.float32)
                # mean deviation in -1..1
                mean_dev = float(np.mean((last_vec - 50.0) / 50.0))
                # small additive bias (scaled) to each dim
                for k in ['arousal', 'valence', 'expectation']:
                    if k in result:
                        result[k] = float(np.clip(result[k] + (mean_dev * 3.0), 0.0, 100.0))
            except Exception:
                pass

        result['adaptive_scores'] = adaptive_scores
        result['adaptive_n_samples'] = voice_norm.n_samples
        return result

    def _predict(self, pca_arr: np.ndarray) -> Dict[str, float]:
        preds = {}
        for label in ["arousal", "valence", "expectation"]:
            model = self._load_model(label)
            preds[label] = float(model.predict(pca_arr)[0])
        # Respect apply_calibration toggle
        if getattr(self, 'apply_calibration', True):
            return self._adjust_with_calibration(preds)
        return preds

    def set_calibration(self, calibration_data: Optional[dict]):
        """Apply personalized reference points for voice predictions.

        Expects calibration_data with neutral/happy/sad keys. Each may include a nested
        "voice" object (from combined face+voice calibration) or direct arousal/valence/expectation values.
        """
        self.calibration = calibration_data or {}

        def _extract(entry: Optional[dict]):
            if not entry or not isinstance(entry, dict):
                return None
            # Prefer nested voice block if present
            if isinstance(entry.get("voice"), dict):
                return entry["voice"]
            return entry

        self.neutral_ref = _extract(self.calibration.get("neutral"))
        self.happy_ref = _extract(self.calibration.get("happy"))
        self.sad_ref = _extract(self.calibration.get("sad"))

    def _adjust_with_calibration(self, raw_scores: Dict[str, float]) -> Dict[str, float]:
        """Normalize scores to user's voice range using calibration reference points."""
        if not self.neutral_ref:
            return raw_scores

        def val(ref: Optional[dict], key: str, default: float) -> float:
            return float(ref.get(key, default)) if isinstance(ref, dict) else default

        adjusted = {}
        for dim in ["arousal", "valence", "expectation"]:
            raw_val = float(raw_scores.get(dim, 0.0))
            neutral_val = val(self.neutral_ref, dim, 50.0)
            happy_val = val(self.happy_ref, dim, neutral_val + 25.0)
            sad_val = val(self.sad_ref, dim, neutral_val - 25.0)

            if raw_val >= neutral_val:
                if happy_val > neutral_val:
                    normalized = ((raw_val - neutral_val) / (happy_val - neutral_val)) * 50.0 + 50.0
                else:
                    normalized = 50.0
            else:
                if neutral_val > sad_val:
                    normalized = ((raw_val - sad_val) / (neutral_val - sad_val)) * 50.0
                else:
                    normalized = 50.0

            adjusted[dim] = float(np.clip(normalized, 0.0, 100.0))

        return adjusted


class MLPVoicePredictorAdapter:
    """Adapter to expose MLPVoicePredictor with the backend API shape."""

    def __init__(self, mlp_dir: Optional[Path] = None):
        if MLPVoicePredictor is None:
            raise ImportError("MLPVoicePredictor not available; ensure bamboo/test_mlp deps are installed")
        self.mlp = MLPVoicePredictor(mlp_dir) if mlp_dir else MLPVoicePredictor()
        import logging as _log
        _logger = _log.getLogger(__name__)
        _logger.info(f"🔧 MLPVoicePredictorAdapter initialized with mlp_dir={mlp_dir}")
        _logger.info(f"   MLP model info: {self.mlp.model_info()}")
        # Disable voice calibration overlays; adaptive/session smoothing stays internal
        if hasattr(self.mlp, "apply_calibration"):
            try:
                self.mlp.apply_calibration = False
                _logger.info(f"   ✅ apply_calibration → False")
            except Exception:
                pass
        # Ensure session-level adaptive normalization is ENABLED
        if hasattr(self.mlp, "apply_session_calibration"):
            try:
                self.mlp.apply_session_calibration = True
                _logger.info(f"   ✅ apply_session_calibration → True")
            except Exception:
                pass
        # Ensure temporal smoothing is enabled
        if hasattr(self.mlp, "enable_temporal_smoothing"):
            try:
                self.mlp.enable_temporal_smoothing = True
                _logger.info(f"   ✅ enable_temporal_smoothing → True")
            except Exception:
                pass

    def predict_from_pcm(self, pcm: np.ndarray, sample_rate: int) -> Dict[str, float]:
        pcm = np.asarray(pcm, dtype=np.float32)
        with io.BytesIO() as buf:
            sf.write(
                buf,
                pcm,
                samplerate=int(sample_rate) if sample_rate else 16000,
                subtype="PCM_16",
                format="WAV",
            )
            wav_bytes = buf.getvalue()
        out = self.mlp.predict_wav_bytes(wav_bytes)
        dbg = out.get("debug", {}) if isinstance(out, dict) else {}
        
        # Log the full pipeline output efficiently (only show on errors or every 10 predictions)
        raw = dbg.get("raw", {})
        smoothed = dbg.get("smoothed", {})
        adjusted = dbg.get("adjusted", {})
        final = {
            "arousal": float(out.get("arousal", 0.0)),
            "valence": float(out.get("valence", 0.0)),
            "expectation": float(out.get("expectation", 0.0))
        }
        
        result = {
            "arousal": final["arousal"],
            "valence": final["valence"],
            "expectation": final["expectation"],
            # Map adaptive fields for downstream consumers; use adjusted as proxy
            "adaptive_scores": adjusted or smoothed or {},
            "adaptive_n_samples": dbg.get("n_samples", 0),
        }
        if dbg:
            result["debug"] = dbg
        return result

    def set_calibration(self, calibration: Optional[dict]):
        # Intentionally ignore external calibration for voice; adaptive pipeline self-normalizes
        return

    def reset_session_state(self):
        if hasattr(self.mlp, "reset_session_state"):
            self.mlp.reset_session_state()


def get_default_voice_predictor() -> VoicePredictor:
    pipeline = os.getenv("VOICE_PIPELINE", "mlp").lower()
    if pipeline == "mlp" and MLPVoicePredictor is not None:
        try:
            mlp_dir_env = os.getenv("VOICE_MLP_DIR", "")
            mlp_dir = Path(mlp_dir_env) if mlp_dir_env else None
            return MLPVoicePredictorAdapter(mlp_dir)
        except Exception:
            # Fallback to legacy if MLP init fails
            pass

    pca_path   = Path(os.getenv("VOICE_PCA_PATH",   _MIGRATION_DIR / "voice_pca_audio_10.joblib"))
    models_dir = Path(os.getenv("VOICE_MODELS_DIR", _MIGRATION_DIR / "models"))
    return VoicePredictor(str(pca_path), str(models_dir))
