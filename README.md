# Deploy Model: Prediksi Perkembangan Penyakit Diabetes


## Struktur folder

```
deploy-model-diabetes/
├── train_model.py      # melatih model -> model.pkl + model_info.json
├── model.pkl           # model tersimpan (pickle)
├── model_info.json     # metrik model, ditampilkan di web
├── app.py              # aplikasi Flask (halaman web + REST API)
├── templates/
│   └── index.html      # tampilan form & hasil prediksi
├── requirements.txt    # daftar library
├── Procfile            # perintah start untuk Heroku
└── .python-version     # versi Python untuk server
```

## Langkah 1 – Siapkan environment (Anaconda + VS Code)

1. Extract ZIP, lalu buka folder `deploy-model-diabetes` di VS Code (File → Open Folder).
2. Buka terminal dengan `Ctrl+J`, lalu jalankan:

```bash
conda create --name deploy-model-diabetes python=3.12
conda activate deploy-model-diabetes
pip install -r requirements.txt
```

## Langkah 2 – Latih model

```bash
python train_model.py
```

Perintah ini membuat ulang `model.pkl` dan `model_info.json` dengan versi library di laptop kamu. Model sebaiknya dilatih ulang di sini, karena file pickle harus dimuat dengan versi scikit-learn yang sama dengan saat model disimpan. Screenshot output di terminal untuk laporan.

## Langkah 3 – Tes di laptop

```bash
python app.py
```

Buka `http://127.0.0.1:5000`, isi form, lalu klik **Prediksi**. Kalau sudah, hentikan server dengan `Ctrl+C`.

Tes REST API (opsional, dari terminal kedua):

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d "{\"age\":60,\"sex\":2,\"bmi\":32,\"bp\":110,\"s1\":220,\"s2\":140,\"s3\":38,\"s4\":6,\"s5\":5.3,\"s6\":105}"
```

## Langkah 4a – Deploy ke Heroku (sesuai slide)

> Heroku sudah tidak punya paket gratis. Kamu perlu memasukkan kartu dan memilih paket berbayar (Eco/Basic).

1. Install [Heroku CLI](https://devcenter.heroku.com/articles/heroku-cli), lalu login di dashboard Heroku.
2. Klik **New → Create new app** dan beri nama app, misalnya `deploy-model-diabetes-namamu`.
3. Di terminal VS Code, jalankan:

```bash
heroku login
git init
heroku git:remote -a deploy-model-diabetes-namamu
git add .
git commit -am "deployment pertama"
git push heroku master
```

Jika branch kamu bernama `main`, gunakan `git push heroku main`.

4. Setelah selesai, terminal menampilkan URL seperti `https://deploy-model-diabetes-namamu-xxxx.herokuapp.com/`. Buka URL itu dan coba prediksi.

## Langkah 4b – Alternatif gratis: Render

1. Upload folder proyek ke repository GitHub baru:

```bash
git init
git add .
git commit -m "deployment pertama"
git branch -M main
git remote add origin https://github.com/USERNAME/deploy-model-diabetes.git
git push -u origin main
```

2. Login ke [render.com](https://render.com) dengan GitHub, lalu pilih **New → Web Service** dan pilih repository tadi.
3. Isi pengaturannya:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
   - **Instance Type:** Free
4. Klik **Create Web Service** dan tunggu sampai statusnya *Live*. URL-nya berbentuk `https://deploy-model-diabetes.onrender.com`.

Di paket gratis Render, aplikasi akan "tidur" kalau tidak dipakai. Akses pertama setelah itu butuh sekitar 1 menit.

## Keterangan fitur

| Fitur | Keterangan |
|---|---|
| age | Usia (tahun) |
| sex | Jenis kelamin (kode 1/2 dari dataset asli) |
| bmi | Body Mass Index |
| bp | Rata-rata tekanan darah |
| s1 | Kolesterol total (TC) |
| s2 | LDL |
| s3 | HDL |
| s4 | Rasio kolesterol total / HDL |
| s5 | Log trigliserida serum |
| s6 | Gula darah |

*Aplikasi ini dibuat untuk tugas kuliah, bukan alat diagnosis medis.*
