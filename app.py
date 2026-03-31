from flask import Flask, request, jsonify, render_template, redirect, url_for
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from tensorflow.keras.applications.efficientnet import preprocess_input
import io
from PIL import Image
import openai
import os


app = Flask(__name__)
CORS(app)

openai.api_key = os.getenv("OPENAI_API_KEY")

# Load model
model = tf.keras.models.load_model("skin_model_v2.h5")

class_names = [
    "Melanocytic nevi",
    "Melanoma",
    "Benign keratosis-like lesions",
    "Basal cell carcinoma",
    "Actinic keratoses",
    "Vascular lesions",
    "Dermatofibroma"
]

IMG_SIZE = 224


def prepare_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def explain_prediction(label, confidence):
    prompt = f"""
    I have a skin disease prediction:
    Disease: {label}
    Confidence: {confidence*100:.2f}%
    
    Explain what this disease is in simple terms, possible causes, symptoms, and general advice.
    Keep it short and easy to understand for a patient.
    """
    try:
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=150
        )
        explanation = response.choices[0].message.content.strip()
        return explanation
    except Exception as e:
        print("Error explaining prediction:", e)
        return "Explanation not available."

@app.route("/")
def home():
    return redirect(url_for("diagnostic"))

# Diagnostic page
@app.route("/diagnostic")
def diagnostic():
    return render_template("diagnostic.html")


# Prediction API
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    img_bytes = file.read()
    img_array = prepare_image(img_bytes)

    preds = model.predict(img_array)[0]
    top_idx = preds.argsort()[-3:][::-1]

    top3 = []
    for i in top_idx:
        label = class_names[i]
        confidence = float(preds[i])
        explanation = explain_prediction(label, confidence)  # <-- call LLM here
        top3.append({
            "label": label,
            "confidence": confidence,
            "explanation": explanation
        })

    return jsonify({"top3": top3})


if __name__ == "__main__":
    app.run(debug=True)