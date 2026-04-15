from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys
import base64
import tempfile
from pathlib import Path

# Ensure repo root is on path so we can import scripts
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Add audio feature extractor path
EXTRACTOR_DIR = ROOT / 'facevoice2eeg' / 'audio-feature-extraction'
sys.path.insert(0, str(EXTRACTOR_DIR))

from scripts import live_pipeline
import joblib
import json
import numpy as np
import pandas as pd

from alternative_feature_extraction import FastFeatureExtractor  # type: ignore
from audio_features.audio_utils import validate_audio_file  # type: ignore


app = Flask(__name__)
CORS(app)

# Default artifacts (adjust paths if needed)
PCA_JOBLIB = ROOT / 'pca_transformers_10comp_reconstructed.joblib'
MODELS_DIR = ROOT / 'facevoice2eeg' / 'just_trained_models'
TOP_FEATURES = ROOT / 'results' / 'pca_component_top_features.json'

# Voice artifacts (power-only models trained on PCA features)
VOICE_PCA_JOBLIB = ROOT / 'voice_pca_audio_10.joblib'
VOICE_MODELS = {
    'arousal': ROOT / 'results' / 'models' / 'audio_power_arousal_model.joblib',
    'valence': ROOT / 'results' / 'models' / 'audio_power_valence_model.joblib',
    'expectation': ROOT / 'results' / 'models' / 'audio_power_expectation_model.joblib',
}

# Optional fast PCA trained on raw-audio features
VOICE_PCA_FAST_JOBLIB = ROOT / 'voice_pca_audio_fast.joblib'

_fast_extractor: FastFeatureExtractor | None = None

_voice_scaler = None
_voice_pca = None
_voice_feature_columns = None
_voice_models_cache: dict[str, object] = {}


def load_top_features():
    if TOP_FEATURES.exists():
        with open(TOP_FEATURES, 'r') as f:
            return json.load(f)
    return {}


def _get_fast_extractor():
    """Singleton FastFeatureExtractor."""
    global _fast_extractor
    if _fast_extractor is None:
        _fast_extractor = FastFeatureExtractor()
    return _fast_extractor


def _load_voice_pca():
    """Lazy-load voice scaler/PCA bundle."""
    global _voice_scaler, _voice_pca, _voice_feature_columns
    if _voice_scaler is not None and _voice_pca is not None:
        return _voice_scaler, _voice_pca, _voice_feature_columns

    joblib_path = VOICE_PCA_FAST_JOBLIB if VOICE_PCA_FAST_JOBLIB.exists() else VOICE_PCA_JOBLIB
    if not joblib_path.exists():
        raise FileNotFoundError(f"Voice PCA not found (checked {VOICE_PCA_FAST_JOBLIB} and {VOICE_PCA_JOBLIB})")

    bundle = joblib.load(joblib_path)
    _voice_scaler = bundle.get('scaler')
    _voice_pca = bundle.get('pca')
    _voice_feature_columns = bundle.get('feature_columns')
    return _voice_scaler, _voice_pca, _voice_feature_columns


def _load_voice_model(label: str):
    """Load a cached scikit-learn regressor for a given label."""
    if label in _voice_models_cache:
        return _voice_models_cache[label]

    path = VOICE_MODELS.get(label)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Voice model missing for {label}: {path}")

    bundle = joblib.load(path)
    model = bundle.get('model', bundle)
    _voice_models_cache[label] = model
    return model


@app.route('/voice_feature_schema', methods=['GET'])
def voice_feature_schema():
    """Return expected raw feature columns for voice PCA."""
    try:
        _, _, feat_cols = _load_voice_pca()
    except Exception as e:
        return jsonify({'error': f'Failed to load voice PCA: {e}'}), 500
    return jsonify({
        'feature_columns': feat_cols or [],
        'count': len(feat_cols) if feat_cols is not None else 0
    })


@app.route('/predict_live', methods=['POST'])
def predict_live():
    """Accept JSON payload with:
    - landmarks: list of frames. Each frame can be dict {x_0:..., y_0:..., z_0:...}
                 or list/array matching columns in the uploaded CSV schema.
    - model: path or name of model file under `facevoice2eeg/just_trained_models` (optional)
    - seq_len: optional integer (defaults to 50)
    """
    payload = request.get_json()
    if payload is None:
        return jsonify({'error': 'Invalid JSON payload'}), 400

    landmarks = payload.get('landmarks')
    if landmarks is None:
        return jsonify({'error': 'Missing landmarks field'}), 400

    model_spec = payload.get('model') or payload.get('emotion') or 'expectation_LSTM.pt'
    # Resolve model path
    model_path = Path(model_spec)
    if not model_path.exists():
        # look under MODELS_DIR
        candidate = MODELS_DIR / model_spec
        if candidate.exists():
            model_path = candidate
        else:
            # try exact filename in just_trained_models
            candidate2 = ROOT / 'facevoice2eeg' / 'just_trained_models' / model_spec
            if candidate2.exists():
                model_path = candidate2
            else:
                return jsonify({'error': f'Model not found: {model_spec}'}), 400

    seq_len = int(payload.get('seq_len', 50))

    # Create DataFrame from landmarks
    import pandas as pd
    try:
        # landmarks can be list[dict] or list[list]
        if isinstance(landmarks, list) and len(landmarks) > 0 and isinstance(landmarks[0], dict):
            lm_df = pd.DataFrame(landmarks)
        else:
            lm_df = pd.DataFrame(landmarks)
    except Exception as e:
        return jsonify({'error': f'Could not parse landmarks: {e}'}), 400

    # Load PCA transformer
    if not PCA_JOBLIB.exists():
        return jsonify({'error': f'PCA transformer not found at {PCA_JOBLIB}'}), 500
    try:
        scaler, pca = live_pipeline.load_pca_transformer(str(PCA_JOBLIB))
    except Exception as e:
        return jsonify({'error': f'Failed to load PCA transformer: {e}'}), 500

    # Convert to flat arr and then pcs
    flat = live_pipeline.landmarks_dataframe_to_flat(lm_df)
    pcs = live_pipeline.landmarks_to_pca(flat, scaler, pca)

    if pcs.shape[0] < seq_len:
        return jsonify({'error': f'Not enough frames ({pcs.shape[0]}) for requested seq_len={seq_len}'}), 400

    seq_window = pcs[-seq_len:]

    # load model
    try:
        model, device = live_pipeline.load_model(str(model_path))
    except Exception as e:
        return jsonify({'error': f'Failed to load model: {e}'}), 500

    pred = live_pipeline.predict_sequence(model, device, seq_window)
    base, importance = live_pipeline.permutation_importance_single_sequence(model, device, seq_window, baseline_pred=pred)

    top_feats = load_top_features()

    out = {
        'prediction': pred,
        'pca_vector': seq_window[-1].tolist(),
        'importance_pct': importance,
        'pca_top_features': top_feats
    }
    return jsonify(out)


@app.route('/predict_voice', methods=['POST'])
def predict_voice():
    """Predict audio-derived signals using voice PCA + saved regressors.

    Payload options:
    - pca: list of 10 PCA values (preferred, already transformed)
    - raw_features: list or dict of raw voice features matching the PCA bundle's feature_columns
    """
    payload = request.get_json()
    if payload is None:
        return jsonify({'error': 'Invalid JSON payload'}), 400

    pca_values = payload.get('pca') or payload.get('pca_frame')
    raw_features = payload.get('raw_features') or payload.get('raw')

    try:
        scaler, pca, feat_cols = _load_voice_pca()
    except Exception as e:
        return jsonify({'error': f'Failed to load voice PCA: {e}'}), 500

    arr_pca = None
    source = None

    if raw_features is not None:
        if feat_cols is None:
            return jsonify({'error': 'Voice PCA joblib missing feature_columns for raw mode'}), 500
        try:
            if isinstance(raw_features, dict):
                vec = []
                missing = []
                for c in feat_cols:
                    if c in raw_features:
                        vec.append(raw_features[c])
                    else:
                        missing.append(c)
                if missing:
                    return jsonify({'error': f'Missing raw feature(s): {missing[:5]} ...'}), 400
                raw_arr = np.array(vec, dtype=np.float32).reshape(1, -1)
            else:
                raw_arr = np.array(raw_features, dtype=np.float32).reshape(1, -1)
                if raw_arr.shape[1] != len(feat_cols):
                    return jsonify({'error': f'Expected {len(feat_cols)} raw features, got {raw_arr.shape[1]}'}), 400
            scaled = scaler.transform(raw_arr) if scaler is not None else raw_arr
            arr_pca = pca.transform(scaled)
            source = 'raw'
        except Exception as e:
            return jsonify({'error': f'Failed to process raw features: {e}'}), 400

    elif pca_values is not None:
        try:
            arr = np.array(pca_values, dtype=np.float32).reshape(1, -1)
        except Exception as e:
            return jsonify({'error': f'Could not parse pca vector: {e}'}), 400
        if arr.shape[1] != 10:
            return jsonify({'error': f'Expected 10 PCA values, got {arr.shape[1]}'}), 400
        arr_pca = arr
        source = 'pca'
    else:
        return jsonify({'error': 'Provide either "pca" (list of 10) or "raw_features"'}), 400

    preds = {}
    try:
        for label in ['arousal', 'valence', 'expectation']:
            model = _load_voice_model(label)
            preds[label] = float(model.predict(arr_pca)[0])
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {e}'}), 500

    return jsonify({
        'predictions': preds,
        'used_pca': arr_pca.flatten().tolist(),
        'source': source,
        'feature_mode': 'raw' if source == 'raw' else 'pca',
        'feature_count': len(feat_cols) if source == 'raw' and feat_cols is not None else 10
    })


def _save_temp_audio(data: bytes, suffix: str = '.wav') -> Path:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(data)
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


@app.route('/predict_voice_audio', methods=['POST'])
def predict_voice_audio():
    """Accept raw audio (wav) and run fast feature extraction -> PCA -> regressors.

    Accepts:
    - multipart/form-data with field "file" (wav)
    - binary body with content-type audio/wav
    - JSON with {"audio_base64": "..."}
    """
    # Read audio bytes
    audio_bytes = None
    if request.files:
        f = request.files.get('file')
        if f:
            audio_bytes = f.read()
    elif request.data and request.mimetype and request.mimetype.startswith('audio/'):
        audio_bytes = request.data
    else:
        try:
            payload = request.get_json(silent=True) or {}
            b64 = payload.get('audio_base64')
            if b64:
                audio_bytes = base64.b64decode(b64)
        except Exception:
            audio_bytes = None

    if not audio_bytes:
        return jsonify({'error': 'No audio provided. Send multipart file, audio/wav body, or audio_base64.'}), 400

    tmp_path = _save_temp_audio(audio_bytes, suffix='.wav')

    ok, sr, n = validate_audio_file(str(tmp_path))
    if not ok:
        tmp_path.unlink(missing_ok=True)
        return jsonify({'error': 'Invalid audio file'}), 400

    try:
        fe = _get_fast_extractor()
        feats = fe.extract_features(str(tmp_path), downsample=True)
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        import traceback
        tb = traceback.format_exc()
        return jsonify({'error': f'Feature extraction failed: {e}', 'traceback': tb}), 500
    finally:
        tmp_path.unlink(missing_ok=True)

    try:
        scaler, pca, feat_cols = _load_voice_pca()
    except Exception as e:
        return jsonify({'error': f'Failed to load voice PCA: {e}'}), 500

    df = feats.select_dtypes(include=[np.number]).copy()
    if 'time' in df.columns:
        df = df.drop(columns=['time'])

    if feat_cols:
        missing = [c for c in feat_cols if c not in df.columns]
        if missing:
            app.logger.warning("Missing %d voice feature columns; first few: %s", len(missing), missing[:5])
        df = df.reindex(columns=feat_cols)

        if missing:
            # Fill unseen columns with the scaler mean so their standardized value becomes ~0
            fill_values = {}
            if hasattr(scaler, 'mean_') and len(getattr(scaler, 'mean_', [])) == len(feat_cols):
                mean_map = {col: float(scaler.mean_[idx]) for idx, col in enumerate(feat_cols)}
                for col in missing:
                    fill_values[col] = mean_map.get(col, 0.0)
            else:
                fill_values = {col: 0.0 for col in missing}
            for col, val in fill_values.items():
                df[col] = val
    else:
        df = df.select_dtypes(include=[np.number])

    X = df.values.astype(np.float32)
    if X.shape[0] == 0:
        return jsonify({'error': 'No frames extracted'}), 400
    Xs = scaler.transform(X) if scaler is not None else X
    Xp = pca.transform(Xs)

    # Use last frame's PCA for a quick point prediction
    last = Xp[-1:].reshape(1, -1)

    preds = {}
    try:
        for label in ['arousal', 'valence', 'expectation']:
            model = _load_voice_model(label)
            preds[label] = float(model.predict(last)[0])
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {e}'}), 500

    return jsonify({
        'predictions': preds,
        'used_pca': last.flatten().tolist(),
        'frames': Xp.shape[0],
        'sample_rate': sr
    })


if __name__ == '__main__':
    # Run development server
    app.run(host='0.0.0.0', port=5001, debug=True)
