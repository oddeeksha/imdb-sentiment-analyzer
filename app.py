from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "No text provided"}), 400

    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    confidence = float(np.max(proba))

    return jsonify({
        "sentiment": "positive" if prediction == 1 else "negative",
        "confidence": round(confidence * 100, 1),
        "positive_prob": round(float(proba[1]) * 100, 1),
        "negative_prob": round(float(proba[0]) * 100, 1),
    })

if __name__ == "__main__":
    app.run(debug=True)