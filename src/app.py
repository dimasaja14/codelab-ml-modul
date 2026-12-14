"""Codelab Modul 6: rekomendasi film berbasis konten (content-based)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[0]))  # agar 'import utils' selalu ketemu

import streamlit as st

from movie_utils import load_data_and_models, recommend_movies

st.set_page_config(page_title="Content-Based Movie Recommendation", layout="wide")


@st.cache_resource
def get_resources():
    """Dimuat sekali saja, tidak diulang tiap kali pengguna klik."""
    return load_data_and_models()


df, X, nn, norm_to_index = get_resources()

st.title("Content-Based Movie Recommendation")
st.subheader(f"Jumlah film unik: {len(df):,}")

with st.expander("Lihat daftar judul film"):
    st.dataframe(df[["title_clean", "genres"]].rename(
        columns={"title_clean": "Judul", "genres": "Genre"}), use_container_width=True)

judul = st.text_input("Judul film:")
jumlah = st.number_input("Jumlah rekomendasi:", min_value=1, max_value=20, value=5)

if judul:
    status, hasil = recommend_movies(judul, int(jumlah), df, X, nn, norm_to_index)
    if status == "not_found":
        pesan = "Judul tidak ditemukan."
        if hasil:
            pesan += " Mungkin maksud Anda: " + ", ".join(hasil)
        st.warning(pesan)
    elif status == "empty":
        st.info("Tidak ada rekomendasi untuk film ini.")
    else:
        st.write(f"Rekomendasi untuk **{judul}**:")
        for no, (nama, sim) in enumerate(hasil, start=1):
            st.write(f"{no}. {nama} - Similarity: {sim:.3f}")
