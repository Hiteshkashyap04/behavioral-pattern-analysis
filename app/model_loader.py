"""
model_loader.py

Loads the fine-tuned emotion model, tokenizer, and label encoder
once at startup, and defines the shared constants (emoji map and
word lexicons) used by the analysis functions.
"""

import torch
import joblib
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Load the fine-tuned model, tokenizer, and label encoder
MODEL_DIR = "distilbert_emotion"
device = torch.device("cpu")
emotion_model = (
    AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    .to(device)
    .eval()
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
label_encoder = joblib.load("bert_label_encoder.pkl")

# Emoji shown alongside each detected emotion
EMOTION_EMOJI = {
    "Joy": "\U0001F604",
    "Sadness": "\U0001F622",
    "Anger": "\U0001F620",
    "Fear": "\U0001F628",
    "Surprise": "\U0001F632",
    "Disgust": "\U0001F922",
}

# Lexicons of indicator words for the heuristic components
STRESS_WORDS = {
    "high": ["overwhelmed", "exhausted", "panic", "hopeless",
             "unbearable", "desperate"],
    "medium": ["stressed", "anxious", "worried", "frustrated",
               "nervous", "tense"],
    "low": ["busy", "hectic", "unsure", "rushed"],
}

CONFIDENCE_WORDS = {
    "high": ["confident", "certain", "sure", "capable",
             "determined", "ready"],
    "low": ["maybe", "unsure", "doubt", "cannot", "confused",
            "lost", "impossible"],
}
