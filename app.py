import streamlit as st
import numpy as np
import pickle

# 1. Konfigurasi Halaman (Opsional untuk mempercantik UI)
st.set_page_config(page_title="Rekomendasi Tanaman", page_icon="🌱", layout="centered")

# 2. Fungsi untuk Memuat Model dan Scaler menggunakan Pickle
@st.cache_resource
def load_model():
    # Membuka dan memuat model.pkl
    with open('model_tanaman.pkl', 'rb') as file_model:
        model = pickle.load(file_model)
        
    # Membuka dan memuat scaler.pkl
    with open('scaler.pkl', 'rb') as file_scaler:
        scaler = pickle.load(file_scaler)
        
    return model, scaler

# Memanggil fungsi load dan menambahkan penanganan error
try:
    model, scaler = load_model()
except FileNotFoundError:
    st.error("⚠️ File model.pkl atau scaler.pkl tidak ditemukan. Pastikan file sudah ada di folder proyek.")
    st.stop() # Menghentikan eksekusi kode di bawahnya jika file tidak ada

# 3. Antarmuka Web (UI) Utama
st.title("🌱 Sistem Rekomendasi Tanaman Presisi")
st.markdown("Masukkan data metrik sensor lingkungan dan kondisi tanah untuk mendapatkan rekomendasi tanaman yang paling optimal.")
st.divider()

# Membuat form input dalam 2 kolom agar terlihat lebih rapi
col1, col2 = st.columns(2)

with col1:
    st.subheader("🧪 Kandungan Tanah")
    N = st.number_input("Rasio Nitrogen (N)", min_value=0.0, max_value=200.0, value=50.0, step=1.0)
    P = st.number_input("Rasio Fosfor (P)", min_value=0.0, max_value=200.0, value=50.0, step=1.0)
    K = st.number_input("Rasio Kalium (K)", min_value=0.0, max_value=250.0, value=50.0, step=1.0)
    ph = st.number_input("Nilai pH Tanah", min_value=0.0, max_value=14.0, value=6.5, step=0.1)

with col2:
    st.subheader("🌤️ Kondisi Lingkungan")
    temp = st.number_input("Suhu (°C)", min_value=0.0, max_value=60.0, value=25.0, step=0.1)
    humidity = st.number_input("Kelembaban (%)", min_value=0.0, max_value=100.0, value=70.0, step=1.0)
    rainfall = st.number_input("Curah Hujan (mm)", min_value=0.0, max_value=400.0, value=100.0, step=1.0)

st.divider()

# 4. Tombol Prediksi
if st.button("🔍 Rekomendasikan Tanaman", use_container_width=True):
    # Menyusun input pengguna ke dalam array 2D dengan urutan fitur yang tepat
    user_input = np.array([[N, P, K, temp, humidity, ph, rainfall]])
    
    try:
        # Melakukan scaling pada input agar skalanya sama dengan saat proses training
        user_input_scaled = scaler.transform(user_input)
        
        # Melakukan prediksi
        hasil_prediksi = model.predict(user_input_scaled)
        
        # Menampilkan hasil dengan kotak notifikasi hijau
        st.success(f"🎉 Berdasarkan data lingkungan, tanaman yang paling cocok adalah: **{hasil_prediksi[0].upper()}**")
        
        # Efek visual tambahan
        st.balloons()
        
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses data: {e}")