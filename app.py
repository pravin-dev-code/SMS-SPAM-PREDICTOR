import os
import pickle
from pathlib import Path

from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

# Load trained ML model and TF-IDF vectorizer
with open(BASE_DIR / "model.pkl", "rb") as f:
    model = pickle.load(f)

with open(BASE_DIR / "vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    message = request.form.get("message", "").strip()

    if not message:
        return render_template(
            "index.html",
            prediction_text="Please enter a message."
        )

    try:
        transformed_message = vectorizer.transform([message])
        prediction = model.predict(transformed_message)[0]

        if prediction == 1:
            result = "🚨 This message is SPAM"
        else:
            result = "✅ This message is NOT SPAM"

        return render_template(
            "index.html",
            prediction_text=result
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Prediction failed. Please try again."
        )


if __name__ == "__main__":
    app.run(debug=True)