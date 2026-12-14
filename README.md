# Codelab: Content-Based Movie Recommendation

Codelab Modul 6 (Praktikum Pembelajaran Mesin): rekomendasi film berbasis konten memakai TF-IDF (judul + genre) dan `NearestNeighbors` (cosine), ditampilkan dengan Streamlit. Dataset: MovieLens small.

Lab Assignment (dashboard 3 model + model ekstra Flask) ada di folder terpisah `..\Lab_Assignment_Dashboard`.

## Cara install dan menjalankan

```powershell
pdm install           # membuat .venv dan memasang library dari pdm.lock
pdm run start         # http://localhost:8501
pdm run tes           # tes otomatis
```

Hentikan server dengan `Ctrl + C`.

## Struktur

```
Codelab_Movie_Recommender/
├─ pyproject.toml, pdm.lock     daftar library dan versi terkunci (hasil pdm init + pdm add)
├─ src/
│  ├─ app.py                    tampilan Streamlit
│  ├─ movie_utils.py            load data/model, preprocessing, fungsi rekomendasi
│  └─ model/                    6 file dari Modul 6 (movies.csv, ratings.csv, titles_index.csv,
│                               tfidf_title.pkl, tfidf_genre.pkl, nn_model.pkl)
└─ tests/                       tes otomatis
```

## Library

streamlit 1.37.0, scikit-learn 1.6.1 (harus sama dengan versi saat `.pkl` disimpan), pandas, joblib, scipy.

## Catatan teknis

- Hanya 3 file `.pkl` resmi dari lab yang dimuat dengan `joblib.load`.
- Preprocessing sudah dibuktikan sama dengan saat training: matriks fitur hasil bangun ulang sama dengan `nn._fit_X` (selisih maksimum sekitar 2e-16) dan jumlah film tepat 9724 (diperiksa di `tests/`).
- Urutan baris data mengikuti `training_index` di `titles_index.csv`.
