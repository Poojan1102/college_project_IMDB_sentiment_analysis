from flask import Flask, request, render_template
from transformers import pipeline

app = Flask(__name__)

# Load Hugging Face model from Hub
classifier = pipeline("sentiment-analysis", model="Poojan11/College_Project")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        text = request.form["review"]
        result = classifier(text)[0]
        prediction = f"{result['label']} (confidence: {result['score']:.2f})"
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
