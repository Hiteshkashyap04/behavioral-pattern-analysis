"""
heuristic_analysis.py

Sentiment, stress, and confidence estimators. Sentiment combines
two established lexicon-based tools (VADER and TextBlob); stress
and confidence use curated word lexicons defined in model_loader.py.

These are transparent, rule-based heuristics — not machine learning.
They are labeled as such throughout the report and the application
interface.
"""

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob

from model_loader import STRESS_WORDS, CONFIDENCE_WORDS

sentiment_analyzer = SentimentIntensityAnalyzer()


def analyze_sentiment(text):
    """Estimate sentiment by averaging VADER and TextBlob."""
    vader_score = sentiment_analyzer.polarity_scores(text)["compound"]
    textblob_score = TextBlob(text).sentiment.polarity
    average = (vader_score + textblob_score) / 2

    if average >= 0.05:
        label = "Positive"
    elif average <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    positivity = round((average + 1) / 2 * 100, 1)
    return {"label": label, "positivity": positivity}


def analyze_stress(text):
    """Estimate stress level from indicator-word counts."""
    text_lower = text.lower()
    high_count = sum(word in text_lower for word in STRESS_WORDS["high"])
    medium_count = sum(word in text_lower for word in STRESS_WORDS["medium"])
    low_count = sum(word in text_lower for word in STRESS_WORDS["low"])

    # High-stress words are weighted most heavily
    score = min(
        100,
        high_count * 30 + medium_count * 15 + low_count * 7 + text.count("!") * 5,
    )
    level = "High" if score >= 60 else "Moderate" if score >= 30 else "Low"
    return {"level": level, "score": score}


def analyze_confidence(text):
    """Estimate confidence level from indicator-word counts."""
    text_lower = text.lower()
    high_count = sum(word in text_lower for word in CONFIDENCE_WORDS["high"])
    low_count = sum(word in text_lower for word in CONFIDENCE_WORDS["low"])

    score = max(0, min(100, 50 + high_count * 10 - low_count * 10))
    level = "High" if score >= 65 else "Moderate" if score >= 40 else "Low"
    return {"level": level, "score": score}
