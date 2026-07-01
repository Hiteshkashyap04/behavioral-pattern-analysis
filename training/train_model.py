"""
train_model.py

Fine-tunes DistilBERT on the balanced emotion dataset produced by
dataset_prep.py. Splits data 70/15/15 (train/validation/test),
trains for 4 epochs, and saves the fine-tuned model, tokenizer,
and label encoder to disk.
"""

import pandas as pd
import torch
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)


def fine_tune_emotion_model():
    """Fine-tune DistilBERT on the balanced emotion dataset."""
    data_frame = pd.read_csv("balanced_dataset.csv")

    # Encode the textual emotion labels as integers
    label_encoder = LabelEncoder()
    data_frame["label"] = label_encoder.fit_transform(data_frame["emotion"])
    joblib.dump(label_encoder, "bert_label_encoder.pkl")

    # Stratified split: 70% train, 15% validation, 15% test
    train_df, temp_df = train_test_split(
        data_frame, test_size=0.30,
        stratify=data_frame["label"], random_state=42,
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50,
        stratify=temp_df["label"], random_state=42,
    )
    test_df.to_csv("test_split.csv", index=False)

    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(texts):
        """Convert raw text into model input tensors."""
        return tokenizer(
            list(texts), truncation=True, padding=True,
            max_length=64, return_tensors="pt",
        )

    class EmotionDataset(torch.utils.data.Dataset):
        """Wraps tokenized text and labels for the Trainer."""

        def __init__(self, texts, labels):
            self.encodings = tokenize(texts)
            self.labels = list(labels)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            item = {key: value[index] for key, value in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[index])
            return item

    train_dataset = EmotionDataset(train_df["text"], train_df["label"])
    val_dataset = EmotionDataset(val_df["text"], val_df["label"])

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=6,
    )

    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        learning_rate=2e-5,
        weight_decay=0.01,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    trainer.train()

    # Persist the fine-tuned model and tokenizer
    model.save_pretrained("distilbert_emotion")
    tokenizer.save_pretrained("distilbert_emotion")
    return model, tokenizer, label_encoder, test_df


if __name__ == "__main__":
    fine_tune_emotion_model()
    print("Training complete. Model saved to ./distilbert_emotion")
