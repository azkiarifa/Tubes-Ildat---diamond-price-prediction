# 💎 DiamondPrice AI — Prediksi Harga Berlian Multi-Model

Aplikasi web Machine Learning **Regresi** untuk memprediksi harga berlian (*Diamond Price Prediction*) menggunakan beberapa algoritma *Ensemble Learning* yang telah melalui tahap **Preprocessing Seragam**, **Seleksi Fitur (`f_regression`)**, dan **Hyperparameter Optimization (HPO)** oleh masing-masing anggota kelompok.

---

## 👥 Model & Anggota Tim

| Model | Anggota | Metode HPO |
| :--- | :--- | :--- |
| **LightGBM** (`LGBMRegressor`) | **Lailatul Badriah** | `RandomizedSearchCV` (5-Fold CV) |
| **Random Forest** (`RandomForestRegressor`) | **Azkia Rifa Arsyana** | `RandomizedSearchCV` (3-Fold CV + Seleksi Fitur) |
| **Gradient Boosting** (`GradientBoostingRegressor`) | **Farrel Rayhan Maulana Putra** | `GridSearchCV` (5-Fold CV + Seleksi Fitur) |
| **XGBoost** (`XGBRegressor`) | **Rizky Nurdiansyah** | `GridSearchCV` (3-Fold CV) |

> **Plug-and-Play**: Ingin menambah model ke-5 (misalnya **AdaBoost**, **CatBoost**, atau **ExtraTrees**) nanti? Lihat bagian **[Cara Menambah Model Baru](#-cara-menambah-model-baru-tanpa-ubah-kode-web)** di bawah!

---

## 📁 Struktur Proyek

```text
Tugas Besar/
├── .streamlit/
│   └── config.toml                    # Tema gelap modern Streamlit
├── artifacts/                         # <-- Hasil export dari Colab / train_and_export.py
│   ├── models/
│   │   ├── lgbm_pipeline.joblib
│   │   ├── rf_pipeline.joblib
│   │   ├── gbr_pipeline.joblib
│   │   └── xgb_pipeline.joblib
│   └── metadata.json                  # Metrik evaluasi, HPO, & seleksi fitur
├── notebooks/
│   ├── colab_train_and_export.ipynb   # Notebook 1-klik Google Colab untuk generate artifacts/
│   └── original/                      # Arsip 4 notebook asli masing-masing anggota
├── src/
│   └── train_and_export.py            # Versi script Python lokal
├── app.py                             # Aplikasi web utama (Streamlit)
├── requirements.txt                   # Daftar library Python
└── README.md
```

---

## 🚀 Cara Menjalankan & Deploy Web (Urutan Paling Gampang)

### Langkah 1 — Generate Model via Google Colab (±2 Menit, Tanpa Install Python!)
1. Buka [Google Colab](https://colab.research.google.com/) → klik **`File` → `Upload notebook`** → pilih file **`notebooks/colab_train_and_export.ipynb`**.
2. *(Opsional)* Di **Cell 3**, ganti `"Anggota 1 (LightGBM)"` dan `"Anggota 2 (Random Forest)"` menjadi nama asli anggota kalian.
3. Klik **`Runtime` → `Run all`** dan tunggu hingga selesai (±1–2 menit).
4. Di akhir proses, file **`artifacts.zip`** akan otomatis terunduh.
5. **Ekstrak `artifacts.zip`** ke dalam folder utama `Tugas Besar/` sehingga susunannya menjadi:
   ```text
   Tugas Besar/
   ├── app.py
   └── artifacts/
       ├── metadata.json
       └── models/
           ├── lgbm_pipeline.joblib
           ├── rf_pipeline.joblib
           ├── gbr_pipeline.joblib
           └── xgb_pipeline.joblib
   ```

> **Alternatif (Jika Python 3.10+ sudah terpasang di laptop):**
> ```bash
> pip install -r requirements.txt
> python src/train_and_export.py
> streamlit run app.py
> ```

---

### Langkah 2 — Upload ke GitHub & Deploy Gratis di Streamlit Cloud (±5 Menit)
1. Buat repository baru (**Public**) di [GitHub](https://github.com/new), misal beri nama `diamond-price-prediction`.
2. Upload seluruh isi folder `Tugas Besar/` ke repository tersebut (pastikan folder `artifacts/` berisi `metadata.json` dan semua `.joblib` ikut ter-upload!).
3. Buka [share.streamlit.io](https://share.streamlit.io/) dan login menggunakan akun GitHub kalian.
4. Klik **`Create app`** → pilih repository `diamond-price-prediction` → pilih branch `main` → isi Main file path: **`app.py`** → klik **`Deploy!`**.
5. Tunggu ±2–3 menit sampai build selesai → aplikasi web kalian resmi online dan dapat diakses lewat link `https://...streamlit.app` untuk presentasi!

---

## ➕ Cara Menambah Model Baru (Tanpa Ubah Kode Web!)

Karena `app.py` membaca daftar model secara dinamis dari `artifacts/metadata.json`, kalian **tidak perlu mengedit `app.py` sama sekali** jika ingin menambah model baru (misal **AdaBoost**):

1. Buka `notebooks/colab_train_and_export.ipynb` (Cell 3) atau `src/train_and_export.py` (`build_model_specs()`).
2. Hapus tanda komentar (`#`) pada blok contoh **AdaBoost** (atau tambahkan dictionary baru dengan estimator & `best_params` hasil HPO anggota tersebut).
3. Jalankan ulang (`Run all`), ekstrak `artifacts.zip` yang baru, lalu upload perubahan folder `artifacts/` ke GitHub.
4. Streamlit Cloud otomatis memperbarui webnya — model ke-5 langsung muncul di dropdown, kartu prediksi, grafik Plotly, dan tabel perbandingan!
