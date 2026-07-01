# AI-Based Behavioral Pattern Analysis System

A web application that analyzes a piece of text and reports its dominant
emotion, sentiment, stress level, and confidence level. Built as a B.Tech
final-year project (Computer Science & Engineering, Bahra University,
Session 2022–2026).

**Live demo:** https://huggingface.co/spaces/wthitesh/behavioral-pattern-analysis

> This tool is intended for self-reflection and awareness. It is **not**
> a diagnostic or clinical tool, and its outputs should not be treated
> as a medical or psychological assessment.

---

## What It Does

Given a piece of text, the system reports:

1. **Emotion** — one of six basic emotions (Joy, Sadness, Anger, Fear,
   Surprise, Disgust), detected by a fine-tuned DistilBERT model.
2. **Sentiment** — Positive / Negative / Neutral, from VADER + TextBlob.
3. **Stress level** — estimated from a curated word lexicon.
4. **Confidence level** — estimated from a curated word lexicon.

Only the emotion classifier is machine-learned and formally evaluated.
Sentiment, stress, and confidence are transparent, rule-based heuristics
and are labeled as such throughout the project — this distinction is a
deliberate design choice, not an oversight.

## Model Performance

Fine-tuned DistilBERT on a balanced, 9,000-sample dataset derived from
[GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions)
(Demszky et al., ACL 2020), mapped to six basic emotions.

| Metric | Score |
|---|---|
| Test accuracy | 75.1% |
| Weighted F1 | 0.748 |

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| Fear | 0.870 | 0.951 | 0.909 |
| Disgust | 0.789 | 0.862 | 0.824 |
| Joy | 0.773 | 0.742 | 0.757 |
| Surprise | 0.763 | 0.720 | 0.741 |
| Anger | 0.624 | 0.636 | 0.630 |
| Sadness | 0.664 | 0.596 | 0.629 |

Anger and sadness are the weakest-performing classes, which reflects a
genuine vocabulary overlap between them rather than a modeling defect.

## Repository Structure

```
.
├── app/                     # The deployed application
│   ├── app.py               # Gradio interface and entry point
│   ├── emotion_detector.py  # DistilBERT inference
│   ├── heuristic_analysis.py# Sentiment / stress / confidence
│   └── model_loader.py      # Model loading + shared constants
├── training/                # Model training pipeline
│   ├── dataset_prep.py      # Load, map, balance GoEmotions
│   ├── train_model.py       # Fine-tune DistilBERT
│   └── evaluate_model.py    # Test-set evaluation + confusion matrix
├── docs/                    # Architecture and data flow diagrams
├── assets/                  # Figures used in the report
├── requirements.txt
└── README.md
```

## Running Locally

```bash
pip install -r requirements.txt

# 1. Prepare the dataset
python training/dataset_prep.py

# 2. Fine-tune the model (requires the prepared dataset)
python training/train_model.py

# 3. Evaluate on the test set
python training/evaluate_model.py

# 4. Launch the app (requires a trained model in ./distilbert_emotion)
cd app && python app.py
```

## Tech Stack

- **Model:** DistilBERT (Hugging Face Transformers), fine-tuned
- **Sentiment:** VADER, TextBlob
- **Interface:** Gradio
- **Deployment:** Hugging Face Spaces (free CPU tier)
- **Visualization:** Plotly, Matplotlib, WordCloud

## Dataset

[GoEmotions](https://arxiv.org/abs/2005.00547) (Demszky et al., 2020),
mapped from 27 fine-grained categories to 6 basic emotions, supplemented
with custom hand-labeled samples, and balanced to 1,500 samples per class
(9,000 total).

## Author

**Hitesh** — B.Tech CSE, Bahra University
Supervisor: Ms. Richa Verma, Assistant Professor, School of CSE

## License

This project is submitted as part of an academic requirement. See
[LICENSE](LICENSE) for reuse terms.
