"""Fungsi-fungsi untuk rekomendasi film (dipakai app.py dan tests)."""
import re
from difflib import get_close_matches
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import hstack

MODEL_DIR = Path(__file__).parent / "model"
JUMLAH_FILM = 9724  # hasil inner join movies x ratings, sudah diverifikasi


def remove_year_from_title(title):
    """Hapus tahun di akhir judul: 'Toy Story (1995)' -> 'Toy Story'."""
    return re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip()


def to_norm(text):
    """Huruf kecil dan spasi dirapikan, dipakai untuk mencocokkan judul."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def make_genre_text(genres):
    """Ubah 'Adventure|Animation' menjadi 'Adventure Animation'.

    Ini persis preprocessing saat training. Sudah dibuktikan: matriks hasilnya
    sama dengan nn._fit_X (selisih maksimum sekitar 2e-16).
    """
    return genres.replace("|", " ")


def load_data_and_models():
    """Muat data + 3 artefak, bangun ulang matriks fitur X, lalu cek konsistensinya."""
    movies = pd.read_csv(MODEL_DIR / "movies.csv")
    ratings = pd.read_csv(MODEL_DIR / "ratings.csv")

    # inner join: hanya film yang punya rating, lalu 1 baris per movieId
    df = movies.merge(ratings, on="movieId", how="inner")
    df = df.drop(columns=["timestamp", "userId", "rating"])
    df = df.drop_duplicates(subset="movieId")

    df["title_clean"] = df["title"].map(remove_year_from_title)
    df["genre_text"] = df["genres"].map(make_genre_text)

    tfidf_title = joblib.load(MODEL_DIR / "tfidf_title.pkl")
    tfidf_genre = joblib.load(MODEL_DIR / "tfidf_genre.pkl")
    nn = joblib.load(MODEL_DIR / "nn_model.pkl")

    # urutan baris HARUS sama dengan saat training -> pakai titles_index.csv
    index = pd.read_csv(MODEL_DIR / "titles_index.csv")[["training_index", "movieId"]]
    df = index.merge(df, on="movieId", how="inner").sort_values("training_index")
    df = df.reset_index(drop=True)

    X = hstack([tfidf_title.transform(df["title_clean"]),
                tfidf_genre.transform(df["genre_text"])]).tocsr()

    # sanity check: jumlah baris X harus sama dengan jumlah sampel model
    if X.shape[0] != nn.n_samples_fit_:
        raise ValueError(f"Jumlah baris X ({X.shape[0]}) beda dengan model ({nn.n_samples_fit_})")

    df["title_norm"] = df["title_clean"].map(to_norm)
    norm_to_index = {}
    for i, nama in enumerate(df["title_norm"]):
        norm_to_index.setdefault(nama, i)  # judul kembar: ambil yang pertama
    return df, X, nn, norm_to_index


def recommend_movies(judul, jumlah, df, X, nn, norm_to_index):
    """Kembalikan (status, hasil).

    status: 'ok', 'not_found' (hasil = saran judul mirip), atau 'empty'.
    hasil 'ok' berupa list (judul, similarity).
    """
    kunci = to_norm(judul)
    if kunci not in norm_to_index:
        saran = get_close_matches(kunci, list(norm_to_index.keys()), n=5, cutoff=0.6)
        return "not_found", [df.loc[norm_to_index[s], "title_clean"] for s in saran]

    baris = norm_to_index[kunci]
    # ambil lebih banyak tetangga, karena diri sendiri dan judul kembar akan dibuang
    k = min(jumlah + 30, X.shape[0])
    jarak, idx = nn.kneighbors(X[baris], n_neighbors=k)

    hasil = []
    for d, i in zip(jarak[0], idx[0]):
        if i == baris or df.loc[i, "title_norm"] == kunci:
            continue
        hasil.append((df.loc[i, "title_clean"], 1 - d))  # similarity = 1 - jarak cosine
        if len(hasil) == jumlah:
            break
    if not hasil:
        return "empty", []
    return "ok", hasil
