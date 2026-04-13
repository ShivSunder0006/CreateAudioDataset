import torch
from transformers import pipeline

class EmotionClassifier:
    def __init__(self, model_name: str = "superb/hubert-large-superb-er"):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"Loading Emotion model '{model_name}' on {self.device}...")
        self.pipe = pipeline(
            "audio-classification", 
            model=model_name, 
            device=self.device
        )
        
        # Map superb tags to our standardized tag list if possible
        # Default superb classes: neu, hap, ang, sad
        self.label_mapping = {
            "neu": "neutral",
            "hap": "happy",
            "ang": "angry",
            "sad": "sad"
        }

    def predict_emotion(self, audio: dict, confidence_threshold: float = 0.75) -> tuple[str, float]:
        """
        Predicts emotion for the given audio.
        Returns a tuple of (emotion_label, score).
        If the highest score is below confidence_threshold, returns (None, score).
        """
        try:
            predictions = self.pipe(audio)
            
            # predictions is typically a list of dicts: [{'score': 0.9, 'label': 'hap'}, ...]
            if not predictions:
                return None, 0.0
                
            # The pipeline sorts by score by default
            best_prediction = predictions[0]
            label = best_prediction["label"]
            score = best_prediction["score"]
            
            if score < confidence_threshold:
                return None, score
                
            standardized_label = self.label_mapping.get(label, label)
            return standardized_label, score
            
        except Exception as e:
            print(f"Emotion classification error: {e}")
            return None, 0.0
