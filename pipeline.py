import os
import uuid
import pandas as pd
import json
from typing import Callable, Optional

from downloader import Downloader
from processor import AudioProcessor
from segmenter import Segmenter
from transcriber import Transcriber
from classifier import EmotionClassifier
import soundfile as sf
import gc
import torch

class SERPipeline:
    def __init__(self, output_dir: str = "dataset"):
        self.output_dir = output_dir
        self.audio_dir = os.path.join(self.output_dir, "audio")
        self.metadata_csv = os.path.join(self.output_dir, "metadata.csv")
        self.metadata_json = os.path.join(self.output_dir, "metadata.json")
        
        os.makedirs(self.audio_dir, exist_ok=True)
        
        # Load or initialize metadata
        if os.path.exists(self.metadata_csv):
            try:
                self.metadata = pd.read_csv(self.metadata_csv).to_dict(orient="records")
            except pd.errors.EmptyDataError:
                self.metadata = []
        else:
            self.metadata = []

        print("Initializing AI models...")
        self.downloader = Downloader(output_dir="temp_audio")
        self.transcriber = Transcriber()
        self.classifier = EmotionClassifier()
        # Segmenter/Processor loaded per task to accommodate sample_rate changes

    def _save_metadata(self):
        df = pd.DataFrame(self.metadata)
        df.to_csv(self.metadata_csv, index=False)
        with open(self.metadata_json, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=4)

    def process_url(self, url: str, sample_rate: int = 16000, progress_cb: Optional[Callable] = None, log_cb: Optional[Callable] = None):
        if log_cb: log_cb(f"Downloading from {url}...")
        
        wav_path = self.downloader.download_audio(url)
        if not wav_path:
            if log_cb: log_cb(f"Failed to download {url}")
            return

        if log_cb: log_cb("Processing audio (Normalizing & Noise reduction)...")
        processor = AudioProcessor(target_sr=sample_rate)
        audio_np, sr = processor.process_file(wav_path)
        
        if len(audio_np) == 0:
            if log_cb: log_cb("Failed to process audio.")
            return

        os.remove(wav_path) # Cleanup temp download

        if log_cb: log_cb("Segmenting audio (VAD & Quality Filter)...")
        segmenter = Segmenter(sample_rate=sr)
        segments = segmenter.split_audio(audio_np)
        
        total_segments = len(segments)
        if log_cb: log_cb(f"Found {total_segments} high-quality segments.")

        for i, segment in enumerate(segments):
            if progress_cb: progress_cb(i / total_segments, f"Processing clip {i+1}/{total_segments}")
            
            # Format for whisper and super/wav2vec2 (they expect dict with array and sampling_rate)
            audio_input = {"array": segment, "sampling_rate": sr}
            
            # Predict Emotion
            emotion, confidence = self.classifier.predict_emotion(audio_input, confidence_threshold=0.75)
            
            if emotion is None:
                continue # Skip low-confidence or unrecognizable clips
                
            # Transcribe
            transcript = self.transcriber.transcribe(audio_input)
            
            if not transcript or len(transcript) < 3: # Skip very short/nonsense transcriptions
                continue

            # We have high confidence! Save it.
            clip_id = str(uuid.uuid4())
            duration = len(segment) / sr
            
            # Creates dataset/audio/happy/
            emotion_dir = os.path.join(self.audio_dir, emotion)
            os.makedirs(emotion_dir, exist_ok=True)
            
            clip_name = f"{clip_id}.wav"
            clip_path = os.path.join(emotion_dir, clip_name)
            
            processor.save_audio(segment, sr, clip_path)
            
            meta_entry = {
                "file_path": f"audio/{emotion}/{clip_name}",
                "transcript": transcript,
                "emotion_label": emotion,
                "confidence_score": round(confidence, 4),
                "duration": round(duration, 2),
                "source_url": url,
                "language": "en" # Adjust if using a multi-lingual model
            }
            self.metadata.append(meta_entry)
            
            # Incremental save
            if i % 10 == 0:
                self._save_metadata()

        self._save_metadata()
        if log_cb: log_cb(f"Finished {url}.")
        
        # Free memory
        del segments
        del audio_np
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
