"""Alternative feature extraction using optional fast backends.

Falls back to the original librosa-based FeatureExtractor when pyAudioAnalysis
is not available (which is the case for the latest wheel that removed the
audioFeatureExtraction helpers). This keeps prediction compatible with the
training features instead of hard failing during import.
"""
import numpy as np
import pandas as pd
import torch
import torchaudio
import soundfile as sf
from scipy.signal import medfilt

_REQUIRED_AF_ATTRS = ('stFeatureExtraction', 'pitch', 'formants', 'harmonic')

try:
    from pyAudioAnalysis import ShortTermFeatures as aF  # type: ignore
    _HAS_FAST_BACKEND = all(hasattr(aF, attr) for attr in _REQUIRED_AF_ATTRS)
except Exception:  # pragma: no cover - optional dependency
    aF = None
    _HAS_FAST_BACKEND = False

# audio_features is not present in this repo; provide a minimal fallback so imports don't fail
try:  # pragma: no cover - optional dependency
    from audio_features.extractor import FeatureExtractor as ReferenceExtractor  # type: ignore
except Exception:  # pragma: no cover - soft fallback
    class ReferenceExtractor:  # type: ignore
        """Fallback extractor that approximates training features using torchaudio/librosa-like ops.

        Produces columns expected by the PCA bundle so downstream reindex does not collapse to scaler means.
        Not identical to training extractor but provides signal-dependent variation.
        """

        def __init__(self, frame_size=0.030625, hop_size=0.01):
            self.frame_size = frame_size
            self.hop_size = hop_size
            self.mfcc_transform = torchaudio.transforms.MFCC(
                sample_rate=16000,
                n_mfcc=13,
                melkwargs={
                    'n_fft': int(frame_size * 16000),
                    'hop_length': int(hop_size * 16000),
                    'n_mels': 40
                }
            )

        def _frame_params(self, sr: int):
            frame_length = max(1, int(sr * self.frame_size))
            hop_length = max(1, int(sr * self.hop_size))
            return frame_length, hop_length

        def extract_features(self, wav_file, downsample=True):
            try:
                y, sr = sf.read(wav_file)
            except Exception:
                return pd.DataFrame()

            if y.ndim > 1:
                y = np.mean(y, axis=1)

            if sr != 16000:
                y = torchaudio.functional.resample(torch.from_numpy(y).float(), sr, 16000).numpy()
                sr = 16000

            frame_length, hop_length = self._frame_params(sr)
            waveform = torch.from_numpy(y).float().unsqueeze(0)

            # MFCCs
            mfccs = self.mfcc_transform(waveform).squeeze(0).numpy() if waveform.numel() else np.zeros((13, 1))

            # Pitch (using detect_pitch_frequency)
            try:
                pitch = torchaudio.functional.detect_pitch_frequency(
                    waveform,
                    sample_rate=sr,
                    frame_time=self.hop_size,
                    win_length=frame_length,
                    freq_low=50,
                    freq_high=400
                ).squeeze(0).numpy()
            except Exception:
                pitch = np.zeros(max(1, mfccs.shape[1]))

            # RMS / intensity
            # RMS / intensity
            if waveform.numel():
                rms_vals = []
                y_np = waveform.squeeze(0).numpy()
                for start in range(0, max(len(y_np) - frame_length + 1, 1), hop_length):
                    frame = y_np[start:start+frame_length]
                    if frame.size == 0:
                        rms_vals.append(0.0)
                    else:
                        rms_vals.append(float(np.sqrt(np.mean(frame ** 2))))
                rms = np.array(rms_vals, dtype=np.float32)
            else:
                rms = np.zeros_like(pitch)
            intensity_db = 20 * np.log10(np.clip(rms, 1e-6, None))

            # Spectral centroid
            try:
                centroid = torchaudio.functional.spectral_centroid(waveform, sample_rate=sr, hop_length=hop_length).squeeze(0).numpy()
            except Exception:
                centroid = np.zeros_like(pitch)

            # STFT for band energies
            try:
                spec = torch.stft(waveform, n_fft=frame_length, hop_length=hop_length, return_complex=True)
                power = spec.abs() ** 2  # (1, freq, frames)
                power_np = power.squeeze(0).numpy()
                freqs = np.fft.rfftfreq(frame_length, 1/sr)
            except Exception:
                power_np = np.zeros((1, len(pitch)))
                freqs = np.linspace(0, sr/2, power_np.shape[0])

            def band_energy(lo, hi):
                idx = np.where((freqs >= lo) & (freqs <= hi))[0]
                if idx.size == 0 or power_np.size == 0:
                    return np.zeros_like(pitch)
                energy = power_np[idx, :].sum(axis=0)
                total = np.clip(power_np.sum(axis=0), 1e-6, None)
                return energy / total

            f0_er = band_energy(75, 300)
            f1_er = band_energy(300, 1000)
            f2_er = band_energy(1000, 2500)
            f3_er = band_energy(2500, 4000)

            # HNR approx using autocorrelation peak ratio
            try:
                from scipy.signal import correlate
                ac = correlate(y, y, mode='full')
                mid = len(ac) // 2
                ac = ac[mid:mid + frame_length]
                if len(ac) > 1:
                    peak = ac[1:].max()
                    noise = ac[0] - peak
                    hnr = 10 * np.log10((peak + 1e-6) / (noise + 1e-6))
                    hnr_series = np.full_like(pitch, hnr, dtype=float)
                else:
                    hnr_series = np.zeros_like(pitch)
            except Exception:
                hnr_series = np.zeros_like(pitch)

            n_frames = max(len(pitch), mfccs.shape[1], len(rms))
            times = np.arange(n_frames) * self.hop_size

            # Pad arrays to same length
            def pad(arr):
                if len(arr) >= n_frames:
                    return arr[:n_frames]
                return np.pad(arr, (0, n_frames - len(arr)), mode='edge')

            mfccs = np.pad(mfccs, ((0, 0), (0, max(0, n_frames - mfccs.shape[1]))), mode='edge') if mfccs.ndim == 2 else np.zeros((13, n_frames))
            pitch = pad(pitch)
            rms = pad(rms)
            intensity_db = pad(intensity_db)
            centroid = pad(centroid)
            f0_er = pad(f0_er)
            f1_er = pad(f1_er)
            f2_er = pad(f2_er)
            f3_er = pad(f3_er)
            hnr_series = pad(hnr_series)

            voiced = (pitch > 0).astype(float)

            # Stddev norm features (global std replicated)
            voiced_std = float(np.std(voiced))
            pitch_std = float(np.std(pitch))
            intensity_std = float(np.std(intensity_db))

            data = {
                'time': times,
                'voiced': voiced,
                'f0_pitch': pitch,
                'intensity_db': intensity_db,
                'hnr': hnr_series,
                'spectral_centroid': centroid,
                'f0_energy_ratio': f0_er,
                'f1_energy_ratio': f1_er,
                'f2_energy_ratio': f2_er,
                'f3_energy_ratio': f3_er,
                'formant_f1': np.zeros(n_frames),
                'formant_f2': np.zeros(n_frames),
                'formant_f3': np.zeros(n_frames),
                'smile_jitterLocal_sma': np.zeros(n_frames),
                'smile_shimmerLocal_sma': np.zeros(n_frames),
                'voiced_stddevNorm': np.full(n_frames, voiced_std),
                'f0_pitch_stddevNorm': np.full(n_frames, pitch_std),
                'intensity_db_stddevNorm': np.full(n_frames, intensity_std)
            }

            for i in range(13):
                data[f'mfcc_{i+1}'] = mfccs[i, :n_frames]

            df = pd.DataFrame(data)

            if downsample and len(df) > 1:
                df = self.downsample_features(df, target_rate=1.0)

            return df

        def downsample_features(self, features, target_rate=1.0):
            # Simple average pooling over 1/target_rate seconds
            if 'time' not in features:
                return features
            features = features.sort_values('time')
            step = max(1, int(1 / target_rate / self.hop_size))
            pooled = []
            for start in range(0, len(features), step):
                chunk = features.iloc[start:start+step]
                pooled.append(chunk.mean(numeric_only=True))
            return pd.DataFrame(pooled)

class FastFeatureExtractor:
    """
    Fast audio feature extractor using optimized implementations.
    
    Uses torchaudio and pyAudioAnalysis for faster feature extraction.
    """
    
    def __init__(self, frame_size=0.030625, hop_size=0.01, device='cpu'):
        """
        Initialize the feature extractor.
        
        Parameters:
            frame_size (float): Frame size in seconds (default 0.030625 ≈ 735/24000 for stable pitch)
            hop_size (float): Hop size in seconds
            device (str): Device to use for torch operations ('cpu' or 'cuda')
        """
        self.frame_size = frame_size
        self.hop_size = hop_size
        self.device = device
        
        self._fallback = ReferenceExtractor(frame_size=frame_size, hop_size=hop_size)

        if _HAS_FAST_BACKEND:
            # Initialize torchaudio transforms only when the fast path is usable
            self.mfcc_transform = torchaudio.transforms.MFCC(
                sample_rate=16000,
                n_mfcc=13,
                melkwargs={
                    'n_fft': int(frame_size * 16000),
                    'hop_length': int(hop_size * 16000),
                    'n_mels': 40
                }
            ).to(device)

            self.spectrogram_transform = torchaudio.transforms.Spectrogram(
                n_fft=int(frame_size * 16000),
                hop_length=int(hop_size * 16000),
                power=2
            ).to(device)
        else:
            self.mfcc_transform = None
            self.spectrogram_transform = None
    
    def extract_features(self, wav_file, downsample=True):
        """
        Extract all acoustic features from a WAV file using faster methods
        
        Parameters:
            wav_file (str): Path to WAV file
            downsample (bool): Whether to downsample features to 1Hz
            
        Returns:
            pd.DataFrame: All extracted features
        """
        if not _HAS_FAST_BACKEND or aF is None or self.mfcc_transform is None:
            # Use the reference (librosa-based) extractor when the fast backend
            # is not available to keep column parity with the training data.
            return self._fallback.extract_features(wav_file, downsample=downsample)

        # Load audio file
        y, sr = sf.read(wav_file)
        if y.ndim > 1:  # Convert stereo to mono
            y = np.mean(y, axis=1)

        # Resample to 16kHz if needed (for torchaudio transforms)
        if sr != 16000:
            y = torchaudio.functional.resample(
                torch.from_numpy(y).float(),
                sr,
                16000
            ).numpy()
            sr = 16000

        # Convert to torch tensor
        y_tensor = torch.from_numpy(y).float().to(self.device)

        # Frame parameters
        frame_length = int(sr * self.frame_size)
        hop_length = int(sr * self.hop_size)
        num_frames = max(1, 1 + int((len(y) - frame_length) / hop_length))

        # Generate timestamp array
        timestamps = np.arange(num_frames) * self.hop_size

        # Create features DataFrame
        features = pd.DataFrame()
        features['time'] = timestamps

        # Extract features using pyAudioAnalysis
        mid_features, short_features, mid_feature_names, short_feature_names = aF.stFeatureExtraction(  # type: ignore[attr-defined]
            y, sr, frame_length, hop_length
        )

        # Add pyAudioAnalysis features
        for i, name in enumerate(short_feature_names):
            features[name] = short_features[i]

        # Extract pitch using pyAudioAnalysis (faster than librosa.pyin)
        pitch, _ = aF.pitch(y, sr, frame_length, hop_length)  # type: ignore[attr-defined]
        features['f0_pitch'] = pitch

        # Extract formants using pyAudioAnalysis
        formants = aF.formants(y, sr, frame_length, hop_length)  # type: ignore[attr-defined]
        features['formant_f1'] = formants[0]
        features['formant_f2'] = formants[1]
        features['formant_f3'] = formants[2]

        # Extract HNR using pyAudioAnalysis
        hnr = aF.harmonic(y, sr, frame_length, hop_length)  # type: ignore[attr-defined]
        features['hnr'] = hnr

        # Extract MFCCs using torchaudio (faster than librosa)
        mfccs = self.mfcc_transform(y_tensor.unsqueeze(0)).squeeze(0).cpu().numpy()
        for i in range(mfccs.shape[0]):
            features[f'mfcc_{i+1}'] = mfccs[i]

        # Extract spectral features using torchaudio
        spectrogram = self.spectrogram_transform(y_tensor.unsqueeze(0)).squeeze(0).cpu().numpy()

        # Calculate spectral centroid
        freqs = np.fft.rfftfreq(frame_length, 1/sr)
        spectral_centroid = np.zeros(num_frames)
        for i in range(num_frames):
            if np.sum(spectrogram[:, i]) > 0:
                spectral_centroid[i] = np.sum(freqs * spectrogram[:, i]) / np.sum(spectrogram[:, i])
        features['spectral_centroid'] = spectral_centroid

        # Calculate energy ratios in frequency bands
        bands = {
            'f0': (75, 300),
            'f1': (300, 1000),
            'f2': (1000, 2500),
            'f3': (2500, 4000)
        }

        total_energy = np.sum(spectrogram, axis=0)
        total_energy_safe = np.where(total_energy > 0, total_energy, 1)

        for name, (low, high) in bands.items():
            indices = np.where((freqs >= low) & (freqs <= high))[0]
            energy = np.sum(spectrogram[indices, :], axis=0)
            features[f'{name}_energy_ratio'] = energy / total_energy_safe

        # Create binary voiced feature
        if 'voiced' in features.columns:
            features['voiced_binary'] = (features['voiced'] > 0.5).astype(float)

        # Downsample if requested
        if downsample:
            features = self.downsample_features(features)

        return features
    
    def downsample_features(self, features, target_rate=1.0):
        """
        Downsample features dataframe to a lower sampling rate.
        
        Parameters:
            features (pd.DataFrame): Original features
            target_rate (float): Target rate in Hz
            
        Returns:
            pd.DataFrame: Downsampled features
        """
        # Delegate to the reference implementation for consistency
        return self._fallback.downsample_features(features, target_rate=target_rate)
