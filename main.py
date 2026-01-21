from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

dense_model = load_model("model_simple.keras")
cnn_model = load_model("model_cnn.keras")

def preprocess_image(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize((28, 28))
    image = np.array(image) / 255.0
    return image

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        file = request.files["image"]
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(file_path)

        image = preprocess_image(file_path)

        dense_input = image.reshape(1, 28, 28)
        cnn_input = image.reshape(1, 28, 28, 1)

        dense_pred = dense_model.predict(dense_input)
        cnn_pred = cnn_model.predict(cnn_input)

        result = {
            "dense_class": int(np.argmax(dense_pred)),
            "dense_prob": float(np.max(dense_pred)),
            "cnn_class": int(np.argmax(cnn_pred)),
            "cnn_prob": float(np.max(cnn_pred)),
            "image": file_path
        }

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
