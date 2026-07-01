"""
app.py

Main entry point. Assembles the four analysis functions into a
single handler and exposes it through a Gradio web interface.
This is the file that runs on Hugging Face Spaces.
"""

import gradio as gr
import plotly.graph_objects as go

from emotion_detector import detect_emotion
from heuristic_analysis import analyze_sentiment, analyze_stress, analyze_confidence


def build_emotion_chart(top_three):
    """Build a horizontal bar chart of the top three emotions."""
    labels = [item["emotion"] for item in top_three]
    scores = [item["score"] for item in top_three]
    fig = go.Figure(go.Bar(x=scores, y=labels, orientation="h"))
    fig.update_layout(
        title="Top Detected Emotions",
        xaxis_title="Confidence (%)",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def run_analysis(text):
    """Run all analyses on the input text and return a summary
    together with the supporting visualization.
    """
    if not text or len(text.strip()) < 10:
        return "Please enter at least 10 characters.", None

    emotion = detect_emotion(text)
    sentiment = analyze_sentiment(text)
    stress = analyze_stress(text)
    confidence = analyze_confidence(text)

    summary = (
        f"Emotion: {emotion['dominant']} {emotion['emoji']} "
        f"({emotion['top3'][0]['score']}%)  |  "
        f"Sentiment: {sentiment['label']}  |  "
        f"Stress: {stress['level']}  |  "
        f"Confidence: {confidence['level']}"
    )

    emotion_chart = build_emotion_chart(emotion["top3"])
    return summary, emotion_chart


# Build the interface
with gr.Blocks(title="Behavioral Pattern Analysis") as demo:
    gr.Markdown("# Behavioral Pattern Analysis")
    gr.Markdown(
        "Enter a piece of text to see its detected emotion, sentiment, "
        "stress level, and confidence level. This tool is intended for "
        "self-reflection and awareness — it is not a diagnostic tool."
    )
    text_input = gr.Textbox(lines=5, label="Enter text to analyze")
    analyze_button = gr.Button("Analyze")
    summary_output = gr.HTML()
    chart_output = gr.Plot()

    analyze_button.click(
        run_analysis,
        inputs=text_input,
        outputs=[summary_output, chart_output],
    )

if __name__ == "__main__":
    demo.launch()
