"""
dataset_prep.py

Loads the GoEmotions dataset, maps its 27 fine-grained labels onto
six basic emotions, incorporates custom hand-labeled samples, and
balances the result to 1,500 rows per class (9,000 rows total).
"""

import pandas as pd
from datasets import load_dataset


def load_and_prepare_dataset():
    """Load GoEmotions, map to six basic emotions, add custom
    samples, and balance the result to 1500 rows per class.

    Returns:
        pandas.DataFrame: balanced dataset with 'text' and
        'emotion' columns, 9000 rows total.
    """
    # Load the simplified GoEmotions configuration
    go_emotions = load_dataset("go_emotions", "simplified")
    data_frame = pd.DataFrame(go_emotions["train"])

    # Mapping from GoEmotions fine-grained labels to the six
    # basic emotions used in this project
    emotion_map = {
        "joy": ["admiration", "amusement", "joy", "love", "optimism",
                "excitement", "gratitude", "pride"],
        "sadness": ["sadness", "grief", "disappointment", "remorse"],
        "anger": ["anger", "annoyance", "disapproval"],
        "fear": ["fear", "nervousness"],
        "surprise": ["surprise", "realization", "confusion"],
        "disgust": ["disgust"],
    }

    def map_to_basic_emotion(label_list):
        """Return the basic emotion for a list of fine labels."""
        for basic_emotion, fine_labels in emotion_map.items():
            if any(label in label_list for label in fine_labels):
                return basic_emotion
        return None  # discard neutral / unmapped rows

    data_frame["emotion"] = data_frame["labels"].apply(map_to_basic_emotion)
    data_frame = data_frame.dropna(subset=["emotion"])

    # Incorporate the custom hand-labeled samples
    custom_samples = pd.read_csv("custom_samples.csv")
    combined = pd.concat(
        [data_frame[["text", "emotion"]], custom_samples],
        ignore_index=True,
    )

    # Balance the dataset to 1500 samples per emotion
    balanced = (
        combined.groupby("emotion", group_keys=False)
        .apply(lambda group: group.sample(n=1500, random_state=42))
    )

    # Shuffle so the classes are not grouped together
    balanced = balanced.sample(frac=1, random_state=42)
    balanced.to_csv("balanced_dataset.csv", index=False)
    return balanced


if __name__ == "__main__":
    df = load_and_prepare_dataset()
    print(f"Prepared balanced dataset: {len(df)} rows")
    print(df["emotion"].value_counts())
