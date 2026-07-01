"""
evaluate_model.py

Evaluates the fine-tuned model on the held-out test set and
produces accuracy, a per-class classification report, and a
confusion matrix figure.
"""

import pandas as pd
import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def evaluate_model():
    """Evaluate the fine-tuned model on the test set and
    produce accuracy, a per-class report, and a confusion
    matrix figure.
    """
    test_df = pd.read_csv("test_split.csv")
    label_encoder = joblib.load("bert_label_encoder.pkl")

    model = AutoModelForSequenceClassification.from_pretrained("distilbert_emotion")
    tokenizer = AutoTokenizer.from_pretrained("distilbert_emotion")
    model.eval()

    encodings = tokenizer(
        list(test_df["text"]), truncation=True, padding=True,
        max_length=64, return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**encodings)
        predictions = torch.argmax(outputs.logits, dim=-1).cpu().numpy()

    true_labels = test_df["label"].values
    accuracy = accuracy_score(true_labels, predictions)
    print("Test accuracy:", round(accuracy * 100, 1), "%")
    print(classification_report(
        true_labels, predictions, target_names=label_encoder.classes_,
    ))

    # Build and display the confusion matrix
    matrix = confusion_matrix(true_labels, predictions)
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Greys",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
    )
    plt.xlabel("Predicted Emotion")
    plt.ylabel("Actual Emotion")
    plt.title("Confusion Matrix of the Emotion Classifier")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=200)
    return accuracy


if __name__ == "__main__":
    evaluate_model()
