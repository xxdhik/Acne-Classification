# Acne Classification Web App 🔍🧴

Aplikasi web berbasis Artificial Intelligence (AI) untuk mengklasifikasikan jenis jerawat pada wajah. Dibangun menggunakan **Python (Flask)** dan **TensorFlow/Keras**, aplikasi ini membantu pengguna mengidentifikasi kondisi kulit mereka dan memberikan referensi visual pembanding dari database.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Flask](https://img.shields.io/badge/Flask-2.x-green)

## 🌟 Fitur Utama

* **Deteksi Otomatis**: Menggunakan model Deep Learning (InceptionV3) untuk mengklasifikasikan gambar jerawat.
* **3 Kelas Diagnosa**:
    1.  Acne Fulminans
    2.  Acne Nodules
    3.  Fungal Acne
* **Visual Reference System**: Menampilkan galeri gambar referensi (pembanding) dari database yang sesuai dengan hasil diagnosa agar pengguna dapat memvalidasi kemiripan visual.
* **User-Friendly Interface**:
    * Drag & Drop image upload.
    * Pratinjau gambar (Image Preview).
    * Tampilan responsif dan bersih (Clean UI).
* **Galeri Riwayat**: Menyimpan gambar yang diupload ke dalam galeri lokal (folder uploads).

## 🛠️ Teknologi yang Digunakan

* **Backend**: Python, Flask
* **Machine Learning**: TensorFlow, Keras (Model `.h5` custom)
* **Image Processing**: NumPy, Pillow (PIL)
* **Frontend**: HTML5, CSS3, JavaScript (Vanilla)

## 📂 Struktur Proyek

```
acne-classification/
├── app.py                      # File utama aplikasi Flask
├── best_inception_stage1.h5    # Model Deep Learning (Pre-trained)
├── templates/                  # Folder file HTML
│   ├── base.html               # Layout dasar (navbar, footer)
│   ├── home.html               # Halaman utama
│   ├── predict.html            # Halaman upload & hasil diagnosa
│   ├── gallery.html            # Halaman galeri
│   └── training_stats.html     # Halaman statistik (opsional)
├── static/
│   ├── css/
│   │   └── style.css           # Styling CSS utama
│   ├── uploads/                # Foto yang diupload user
│   └── references/             # Database gambar referensi
│       ├── acne fulminans/
│       ├── acne nodules/
│       └── fungal acne/
└── README.md
```




---

## 🚀 Instalasi & Menjalankan Aplikasi

### 1. Clone Repository
```bash
git clone https://github.com/username-anda/acne-classification.git
cd acne-classification
```

### 2. Buat Virtual Environment (opsional, disarankan)
Windows
```bash
python -m venv venv
venv\\Scripts\\activate
```

Mac/Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install flask tensorflow numpy pillow werkzeug
```

### 4. Jalankan Aplikasi
```bash
python app.py
```

### 5. Buka di Browser
Akses di:
```bash
http://127.0.0.1:5000/
```

🧠 Informasi Model

Model disimpan pada file best_inception_stage1.h5.
Model ini dilatih menggunakan arsitektur InceptionV3 dan preprocessing sebagai berikut:
Gambar di-resize sesuai input model
Normalisasi menggunakan preprocess_input (InceptionV3)

⚠️ Disclaimer

Aplikasi ini dikembangkan untuk tujuan edukasi dan penelitian.
Hasil prediksi AI bukan pengganti diagnosa medis profesional.
Konsultasikan masalah kulit dengan dokter spesialis kulit (dermatologist).