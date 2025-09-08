import gradio as gr
from transformers import pipeline

# Load pipeline from Hugging Face Hub
classifier = pipeline("sentiment-analysis", model="Poojan11/College_Project")

def predict(text):
    result = classifier(text)[0]
    return f"{result['label']} (confidence: {result['score']:.2f})"

iface = gr.Interface(fn=predict,
                     inputs=gr.Textbox(lines=4, placeholder="Enter a movie review..."),
                     outputs="text",
                     title="IMDB Sentiment Analysis",
                     description="Enter a movie review and get sentiment prediction (positive/negative).")

iface.launch(share=True)
