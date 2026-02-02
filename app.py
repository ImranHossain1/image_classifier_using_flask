from flask import Flask, render_template, request
import os

from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import (
    ResNet50,
    preprocess_input,
    decode_predictions
)

app = Flask(__name__)

# Load model ONCE (very important)
model = ResNet50(weights="imagenet")

# Ensure image folder exists
os.makedirs("images", exist_ok=True)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/", methods=["POST"])
def predict():
    imagefile = request.files["imagefile"]
    image_path = os.path.join("images", imagefile.filename)
    imagefile.save(image_path)

    # Load & preprocess image
    image = load_img(image_path, target_size=(224, 224))
    image = img_to_array(image)
    image = image.reshape((1, 224, 224, 3))
    image = preprocess_input(image)

    # Predict
    yhat = model.predict(image)
    label = decode_predictions(yhat, top=1)[0][0]

    classification = f"{label[1]} ({label[2] * 100:.2f}%)"

    return render_template("index.html", prediction=classification)


if __name__ == "__main__":
    app.run(port=3000, debug=True)
