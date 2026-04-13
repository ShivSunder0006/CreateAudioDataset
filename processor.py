import soundfile as sf
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

class AudioProcessor:
    def __init__(self, target_sr: int = 16000):
        self.target_sr = target_sr

    def process_file(self, file_path: str) -> tuple[np.ndarray, int]:
        """
        Loads an audio file cleanly without using librosa/numba to avoid DLL policies.
        Converts to mono, resamples to target_sr, and normalizes it.
        """
        try:
            waveform, sr = torchaudio.load(file_path)
            
            # Convert stereo to mono by averaging channels
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
                
            # Resample if necessary
            if sr != self.target_sr:
                resampler = T.Resample(sr, self.target_sr)
                waveform = resampler(waveform)
                sr = self.target_sr
                
            y = waveform.numpy()[0]
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return np.array([]), getattr(self, "target_sr", 16000)

        # Normalize audio volume to standard range [-1.0, 1.0]
        max_val = np.max(np.abs(y))
        if max_val > 0:
            y_normalized = y / max_val
        else:
            y_normalized = y

        return y_normalized, sr

    def save_audio(self, audio: np.ndarray, sr: int, output_path: str):
        """
        Saves the processed numpy array back to a WAV file.
        """
        sf.write(output_path, audio, sr, subtype='PCM_16')
