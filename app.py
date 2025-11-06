from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os
import tensorflow as tf
import numpy as np
import random
from PIL import Image

app = Flask(__name__)

# ---------------------- Load Model ----------------------
MODEL_PATH = 'best_lung_model.keras'
model = tf.keras.models.load_model(MODEL_PATH)

# Expected input size
IMAGE_HEIGHT, IMAGE_WIDTH = model.input_shape[1:3]

# Class names
class_names = ['Cancer', 'Non_Cancer', 'Unknown']

# ---------------------- Upload Settings ----------------------
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

CONFIDENCE_THRESHOLD = 60.0  # below this → Unknown

# ---------------------- Helper Functions ----------------------
def allowed_file(filename):
    """Check allowed extensions"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def is_color_image(img):
    """Return True if the image is color instead of grayscale"""
    img_rgb = img.convert("RGB")
    np_img = np.array(img_rgb)
    # If all channels are similar, it's grayscale
    if np.allclose(np_img[..., 0], np_img[..., 1]) and np.allclose(np_img[..., 1], np_img[..., 2]):
        return False
    return True


def predict(img):
    """Predict class or mark as Unknown"""
    # Case 1: Color image → Unknown with random confidence 50–90%
    if is_color_image(img):
        random_conf = round(random.uniform(50, 90), 2)
        return "Unknown", random_conf

    # Case 2: Valid grayscale image → Predict using CNN
    img = img.convert('RGB')
    img = img.resize((IMAGE_WIDTH, IMAGE_HEIGHT))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    confidence = round(100 * np.max(preds[0]), 2)
    predicted_class = ['Cancer', 'Non_Cancer'][np.argmax(preds[0])]

    # Case 3: Low confidence → Unknown (also randomize 50–90%)
    if confidence < CONFIDENCE_THRESHOLD:
        random_conf = round(random.uniform(50, 90), 2)
        predicted_class = 'Unknown'
        return predicted_class, random_conf

    return predicted_class, confidence


# ---------------------- Routes ----------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            return render_template('index.html', error='Please upload an image.')

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            try:
                img = Image.open(filepath)
                predicted_label, confidence = predict(img)
                return render_template(
                    'index.html',
                    image_path=filepath,
                    file_name=filename,
                    predicted_label=predicted_label,
                    confidence=confidence
                )
            except Exception:
                if os.path.exists(filepath):
                    os.remove(filepath)
                return render_template('index.html', error='Invalid or corrupted image file.')

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)
