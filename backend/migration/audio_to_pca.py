#!/usr/bin/env python3
"""End-to-end: raw audio -> fast features -> PCA -> CSV of components.

Examples
--------
python scripts/audio_to_pca.py \
  --audio facevoice2eeg/audio/sample.wav \
  --pca-joblib voice_pca_audio_fast.joblib \
  --out results/sample_pca.csv
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[1]
EXTRACTOR_DIR = ROOT / 'facevoice2eeg' / 'audio-feature-extraction'
sys.path.insert(0, str(EXTRACTOR_DIR))
from alternative_feature_extraction import FastFeatureExtractor  # type: ignore
from audio_features.audio_utils import extract_audio_from_mp4, validate_audio_file  # type: ignore


def load_pca(joblib_path: Path):
    bundle = joblib.load(joblib_path)
    scaler = bundle['scaler']
    pca = bundle['pca']
    feature_columns = bundle.get('feature_columns')
    return scaler, pca, feature_columns


def audio_to_features(audio_path: Path, downsample: bool = True) -> pd.DataFrame:
    is_mp4 = audio_path.suffix.lower() == '.mp4'
    wav_path = audio_path
    if is_mp4:
        tmp = extract_audio_from_mp4(str(audio_path))
        if not tmp:
            raise RuntimeError(f"Failed to extract WAV from {audio_path}")
        wav_path = Path(tmp)
    ok, sr, n = validate_audio_file(str(wav_path))
    if not ok:
        raise RuntimeError(f"Invalid audio file: {audio_path}")
    fe = FastFeatureExtractor()
    return fe.extract_features(str(wav_path), downsample=downsample)


def main():
    ap = argparse.ArgumentParser(description='Raw audio -> fast features -> PCA components')
    ap.add_argument('--audio', required=True, type=Path)
    ap.add_argument('--pca-joblib', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--no-downsample', action='store_true')
    args = ap.parse_args()

    scaler, pca, feat_cols = load_pca(args.pca_joblib)
    feats = audio_to_features(args.audio, downsample=not args.no_downsample)

    # Filter to PCA feature columns if present; else use all numeric except time
    df = feats
    if feat_cols:
        missing = [c for c in feat_cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"Input missing expected PCA features: {missing[:5]} ...")
        df = df[feat_cols]
    else:
        df = df.select_dtypes(include=[np.number])
        if 'time' in df.columns:
            df = df.drop(columns=['time'])

    X = df.values.astype(np.float32)
    Xs = scaler.transform(X) if scaler is not None else X
    Xp = pca.transform(Xs)

    out_df = pd.DataFrame(Xp, columns=[f'pca_{i+1}' for i in range(Xp.shape[1])])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == '__main__':
    main()
