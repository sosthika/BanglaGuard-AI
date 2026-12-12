import os, joblib
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

class ModelNotReady(Exception): pass

class NewsPredictor:
    def __init__(self):
        self.kind = os.getenv("MODEL_TYPE", "baseline").lower()
        self.model = None
        self.transformer = None
        if self.kind == "transformer":
            folder = ARTIFACTS / "banglabert"
            if folder.exists():
                try:
                    import torch
                    from transformers import AutoTokenizer, AutoModelForSequenceClassification
                    self.torch = torch
                    self.tokenizer = AutoTokenizer.from_pretrained(str(folder))
                    self.transformer = AutoModelForSequenceClassification.from_pretrained(str(folder))
                except Exception as exc: print("Transformer load error:", exc)
        else:
            path = ARTIFACTS / "baseline.joblib"
            if path.exists(): self.model = joblib.load(path)

    @property
    def ready(self):
        return self.transformer is not None if self.kind == "transformer" else self.model is not None

    def predict(self, text):
        if not self.ready: raise ModelNotReady("No trained model found. Train the baseline or configure a fine-tuned transformer.")
        if self.kind == "transformer":
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
            with self.torch.no_grad(): probs = self.torch.softmax(self.transformer(**inputs).logits, dim=1)[0].tolist()
            names = self.transformer.config.id2label
            distribution = {str(names[i]).lower(): float(probs[i]) for i in range(len(probs))}
            label = max(distribution, key=distribution.get)
            return label, distribution[label], distribution, "Fine-tuned BanglaBERT"
        probs = self.model.predict_proba([text])[0]
        distribution = {str(c): float(p) for c,p in zip(self.model.classes_, probs)}
        label = max(distribution, key=distribution.get)
        return label, distribution[label], distribution, "TF-IDF + Logistic Regression"
