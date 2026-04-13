import torch
from transformers import pipeline

class Transcriber:
    def __init__(self, model_name: str = "openai/whisper-small"):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"Loading Whisper model '{model_name}' on {self.device}...")
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=self.device,
        )

    def transcribe(self, audio: dict) -> str:
        """
        Transcribes the given audio dict {"array": np.array, "sampling_rate": int}
        """
        try:
            # The pipeline accepts {"array": ..., "sampling_rate": ...}
            result = self.pipe(audio)
            text = result.get("text", "").strip()
            return text
        except Exception as e:
            print(f"Transcription error: {e}")
            return ""
