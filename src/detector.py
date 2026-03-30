"""AI text detector using RoBERTa-based classifier."""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np


class AIDetector:
    """Wrapper around RoBERTa-based AI text detector."""

    def __init__(self, model_name="openai-community/roberta-base-openai-detector", device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"Loading detector: {model_name} on {device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.no_grad()
    def detect(self, text: str) -> float:
        """Return probability that text is AI-generated (0=human, 1=AI)."""
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)
        outputs = self.model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        # Label 1 = "fake" (AI-generated) for this model
        return probs[0, 1].item()

    @torch.no_grad()
    def detect_batch(self, texts: list[str], batch_size: int = 16) -> list[float]:
        """Detect AI probability for a batch of texts."""
        scores = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch, return_tensors="pt", truncation=True,
                max_length=512, padding=True
            ).to(self.device)
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            scores.extend(probs[:, 1].cpu().numpy().tolist())
        return scores


def validate_detector(detector: AIDetector):
    """Quick validation: check detector can distinguish AI vs human text."""
    human_texts = [
        "I went to the store yesterday and forgot my wallet. Had to walk all the way back home.",
        "My dog keeps stealing socks from the laundry basket. It's honestly kind of funny.",
        "The coffee shop on 5th street closed down. Kinda bummed about it.",
    ]
    ai_texts = [
        "Artificial intelligence represents a transformative paradigm shift in computational methodology, fundamentally altering the landscape of technological innovation and human-computer interaction.",
        "In the realm of modern discourse, it is essential to consider the multifaceted implications of technological advancement on societal frameworks and institutional structures.",
        "The intersection of machine learning and natural language processing has yielded remarkable breakthroughs, enabling unprecedented capabilities in automated text generation and analysis.",
    ]

    human_scores = [detector.detect(t) for t in human_texts]
    ai_scores = [detector.detect(t) for t in ai_texts]

    print(f"Human text scores (lower=more human): {[f'{s:.3f}' for s in human_scores]}")
    print(f"AI text scores (higher=more AI):      {[f'{s:.3f}' for s in ai_scores]}")
    print(f"Human avg: {np.mean(human_scores):.3f}, AI avg: {np.mean(ai_scores):.3f}")

    return np.mean(ai_scores) > np.mean(human_scores)


if __name__ == "__main__":
    det = AIDetector()
    ok = validate_detector(det)
    print(f"\nDetector validation {'PASSED' if ok else 'FAILED'}")
