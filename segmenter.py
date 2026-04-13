import numpy as np

class Segmenter:
    def __init__(self, sample_rate: int = 16000, min_duration: float = 2.0, max_duration: float = 5.0):
        self.sample_rate = sample_rate
        self.min_duration = min_duration
        self.max_duration = max_duration

    def rms_energy(self, audio_data: np.ndarray) -> float:
        """Calculate the RMS energy of an audio segment."""
        if len(audio_data) == 0:
            return 0.0
        return np.sqrt(np.mean(audio_data**2))

    def split_audio(self, audio: np.ndarray) -> list[np.ndarray]:
        """
        Segments the full audio into clips using pure NumPy energy heuristics.
        Bypasses strict librosa/C++ requirements perfectly.
        """
        if len(audio) == 0:
            return []

        frame_len = int(self.sample_rate * 0.1) # 100ms frames
        threshold = 0.012 # Silence threshold
        
        segments = []
        current_segment = []
        
        for i in range(0, len(audio), frame_len):
            frame = audio[i:i+frame_len]
            # Simple VAD equivalent using pure numpy
            if self.rms_energy(frame) > threshold:
                current_segment.append(frame)
            else:
                # Silence hit
                if current_segment:
                    concat_seg = np.concatenate(current_segment)
                    if len(concat_seg) / self.sample_rate >= self.min_duration:
                        segments.append(concat_seg)
                current_segment = []
                
        # Leftovers
        if current_segment:
            concat_seg = np.concatenate(current_segment)
            if len(concat_seg) / self.sample_rate >= self.min_duration:
                segments.append(concat_seg)

        # Enforce Max Duration
        final_segments = []
        for seg in segments:
            duration = len(seg) / self.sample_rate
            if duration > self.max_duration:
                max_samples = int(self.max_duration * self.sample_rate)
                for j in range(0, len(seg), max_samples):
                    chunk = seg[j:j+max_samples]
                    if len(chunk) / self.sample_rate >= self.min_duration:
                        final_segments.append(chunk)
            else:
                final_segments.append(seg)
                
        return final_segments
