"""
emotion_detector.py

Core emotion classification using the fine-tuned DistilBERT model.
"""

import numpy as np
import torch

from model_loader import emotion_model, tokenizer, label_encoder, device, EMOTION_EMOJI


def detect_emotion(text):
    """Classify the dominant emotion in a piece of text.

    Args:
        text (str): the input text to analyze.
    Returns:
        dict: dominant emotion, its emoji, the top three
        emotions with confidence scores, and a confidence
        band ('high', 'medium', or 'low').
    """
    encoding = tokenizer(
        text, truncation=True, padding=True, max_length=64,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    # Note: only input_ids and attention_mask are passed — DistilBERT,
    # unlike the original BERT, does not accept token_type_ids.
    with torch.no_grad():
        logits = emotion_model(
            input_ids=input_ids, attention_mask=attention_mask,
        ).logits
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    # Take the three most probable emotions
    top_indices = np.argsort(probabilities)[::-1][:3]
    top_three = [
        {
            "emotion": label_encoder.inverse_transform([index])[0].capitalize(),
            "score": round(float(probabilities[index]) * 100, 1),
        }
        for index in top_indices
    ]

    dominant = top_three[0]["emotion"]
    top_score = top_three[0]["score"]
    confidence = (
        "high" if top_score >= 70 else "medium" if top_score >= 45 else "low"
    )
    return {
        "dominant": dominant,
        "emoji": EMOTION_EMOJI.get(dominant, ""),
        "top3": top_three,
        "confidence": confidence,
    }
