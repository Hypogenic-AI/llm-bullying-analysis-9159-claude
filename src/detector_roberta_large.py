"""Second AI detector using RoBERTa-large for cross-validation."""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np


class AIDetectorLarge:
    """RoBERTa-large based AI text detector."""

    def __init__(self, model_name="openai-community/roberta-large-openai-detector", device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"Loading detector: {model_name} on {device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.no_grad()
    def detect(self, text: str) -> float:
        """Return probability that text is AI-generated."""
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)
        outputs = self.model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        return probs[0, 1].item()


if __name__ == "__main__":
    det = AIDetectorLarge()
    # Quick test
    human = "I went to the store and forgot my wallet. Had to walk back home."
    ai = "The intersection of machine learning and natural language processing has yielded remarkable breakthroughs in automated text generation."
    print(f"Human text score: {det.detect(human):.3f}")
    print(f"AI text score: {det.detect(ai):.3f}")
