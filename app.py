"""
app.py
------
Aplikasi web Flask untuk inferencing model prediksi perkembangan diabetes.

Lokal  : python app.py  -> buka http://127.0.0.1:5000
Server : gunicorn app:app  (dipakai oleh Procfile di Heroku/Render)
"""
import json
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, "model_info.json")) as f:
    model_info = json.load(f)

# Definisi input form: (nama fitur, label, satuan/keterangan, min, max, step, default)
FIELDS = [
    ("age", "Usia", "tahun", 18, 90, 1, 50),
    ("sex", "Jenis kelamin", "kode 1 atau 2 (sesuai dataset asli)", 1, 2, 1, 1),
    ("bmi", "BMI (Body Mass Index)", "kg/m²", 15, 50, 0.1, 25.7),
    ("bp", "Rata-rata tekanan darah", "mmHg", 50, 150, 0.1, 93),
    ("s1", "Kolesterol total (TC)", "mg/dL", 80, 320, 1, 186),
    ("s2", "LDL", "mg/dL", 30, 260, 0.1, 113),
    ("s3", "HDL", "mg/dL", 15, 110, 1, 48),
    ("s4", "Rasio kolesterol total / HDL", "rasio", 1, 10, 0.01, 4),
    ("s5", "Log trigliserida serum", "log", 3, 7, 0.01, 4.62),
    ("s6", "Gula darah", "mg/dL", 50, 130, 1, 91),
]
FEATURES = [f[0] for f in FIELDS]


def kategori(skor):
    """Mengelompokkan skor prediksi agar mudah dibaca."""
    if skor < 100:
        return "Rendah"
    if skor < 200:
        return "Sedang"
    return "Tinggi"


def prediksi(nilai):
    """nilai: dict {fitur: angka} -> skor prediksi (float)."""
    df = pd.DataFrame([[nilai[f] for f in FEATURES]], columns=FEATURES)
    return float(model.predict(df)[0])


@app.route("/", methods=["GET", "POST"])
def index():
    hasil = None
    error = None
    nilai = {f[0]: f[6] for f in FIELDS}

    if request.method == "POST":
        try:
            nilai = {f: float(request.form[f]) for f in FEATURES}
            skor = prediksi(nilai)
            hasil = {"skor": round(skor, 1), "kategori": kategori(skor)}
        except (KeyError, ValueError):
            error = "Semua kolom wajib diisi dengan angka."

    return render_template(
        "index.html", fields=FIELDS, nilai=nilai, hasil=hasil,
        error=error, info=model_info,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Endpoint REST API: kirim JSON berisi 10 fitur, dapatkan prediksi."""
    data = request.get_json(silent=True) or {}
    kurang = [f for f in FEATURES if f not in data]
    if kurang:
        return jsonify({"error": f"Fitur belum lengkap: {kurang}"}), 400
    try:
        skor = prediksi({f: float(data[f]) for f in FEATURES})
    except (TypeError, ValueError):
        return jsonify({"error": "Semua nilai fitur harus berupa angka."}), 400
    return jsonify({"prediksi": round(skor, 1), "kategori": kategori(skor)})


if __name__ == "__main__":
    app.run(debug=True)
