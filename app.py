from flask import Flask, render_template, request, url_for
import tensorflow as tf
import numpy as np
from PIL import Image
import os
from werkzeug.utils import secure_filename
from tensorflow.keras.applications.inception_v3 import preprocess_input 

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load model
model = tf.keras.models.load_model('best_inception_stage1.h5')
INPUT_SIZE = model.input_shape[1]

CLASS_NAMES = ["Acne Fulminans", "Acne Nodules", "Fungal Acne"]

def preprocess(img):
    img = img.resize((INPUT_SIZE, INPUT_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array)

# --- ROUTES ---
@app.route('/')
def home():
    return render_template('home.html', title="Home")

@app.route('/predict_page')
def predict_page():
    return render_template('predict.html', title="Predict", result=None, image_file=None)

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    img = Image.open(filepath).convert("RGB")
    x = preprocess(img)
    pred = model.predict(x)
    result = CLASS_NAMES[np.argmax(pred)]

    # --- LOGIKA BARU UNTUK REFERENSI ---
    # Ubah nama hasil (misal: "Acne Fulminans") menjadi nama folder (misal: "acne fulminans")
    reference_folder_name = result.lower()
    
    # Path lengkap ke folder referensi
    reference_path = os.path.join('static', 'references', reference_folder_name)
    
    reference_images = []
    # Cek apakah folder ada, lalu ambil list gambarnya
    if os.path.exists(reference_path):
        # Ambil semua file gambar (jpg, jpeg, png)
        reference_images = [
            img for img in os.listdir(reference_path) 
            if img.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]

    return render_template(
        'predict.html', 
        title="Predict", 
        result=result, 
        image_file=filename,
        # Kirim data referensi ke template
        ref_folder=reference_folder_name, 
        ref_images=reference_images
    )

@app.route('/gallery')
def gallery():
    images = os.listdir(UPLOAD_FOLDER)
    return render_template('gallery.html', title="Gallery", images=images)

if __name__ == '__main__':
    app.run(debug=True)
