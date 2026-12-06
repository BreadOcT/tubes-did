import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

# 1. Konfigurasi Halaman
st.set_page_config(page_title="Rekomendasi Tanaman", page_icon="🌱", layout="centered")

MODELS_DIR = Path(__file__).resolve().parent / "models"
AVAILABLE_MODELS = {
    "SVM (Support Vector Machine)": ("SVM.pkl", "Scaler_SVM.pkl"),
    "KNN (K-Nearest Neighbors)": ("KNN.pkl", "Scaler_KNN.pkl"),
    "DT (Decision Tree)": ("DT.pkl", "Scaler_DT.pkl"),
}

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FEATURE_LABELS = {
    "N": "Nitrogen (N)",
    "P": "Fosfor (P)",
    "K": "Kalium (K)",
    "ph": "pH Tanah",
    "temperature": "Suhu (°C)",
    "humidity": "Kelembaban (%)",
    "rainfall": "Curah Hujan (mm)",
}

CROP_LABELS_ID = {
    "apple": "Apel",
    "banana": "Pisang",
    "blackgram": "Kacang Hitam",
    "chickpea": "Kacang Arab",
    "coconut": "Kelapa",
    "coffee": "Kopi",
    "cotton": "Kapas",
    "grapes": "Anggur",
    "jute": "Yute",
    "kidneybeans": "Kacang Merah",
    "lentil": "Lentil",
    "maize": "Jagung",
    "mango": "Mangga",
    "mothbeans": "Kacang Moth",
    "mungbean": "Kacang Hijau",
    "muskmelon": "Melon",
    "orange": "Jeruk",
    "papaya": "Pepaya",
    "pigeonpeas": "Kacang Gude",
    "pomegranate": "Delima",
    "rice": "Padi",
    "watermelon": "Semangka",
}


def format_crop(crop_key: str) -> str:
    indo = CROP_LABELS_ID.get(crop_key.lower())
    return f"{indo} ({crop_key.upper()})" if indo else crop_key.upper()


# 2. Fungsi Memuat Model, Scaler, dan Profil Ideal Tanaman
@st.cache_resource
def load_model(model_filename: str, scaler_filename: str):
    with open(MODELS_DIR / model_filename, "rb") as file_model:
        model = pickle.load(file_model)
    with open(MODELS_DIR / scaler_filename, "rb") as file_scaler:
        scaler = pickle.load(file_scaler)
    return model, scaler


@st.cache_data
def load_crop_profiles():
    knn_model, knn_scaler = load_model("KNN.pkl", "Scaler_KNN.pkl")
    X_orig = knn_scaler.inverse_transform(knn_model._fit_X)
    labels = knn_model.classes_[knn_model._y]

    df = pd.DataFrame(X_orig, columns=list(knn_scaler.feature_names_in_))
    df["label"] = labels

    profiles = {}
    for crop, group in df.groupby("label"):
        profiles[crop] = {
            feat: {
                "mean": float(group[feat].mean()),
                "min": float(group[feat].min()),
                "max": float(group[feat].max()),
            }
            for feat in FEATURES
        }
    return profiles


try:
    crop_profiles = load_crop_profiles()
except FileNotFoundError:
    st.error("⚠️ File model di folder `models/` tidak ditemukan. Pastikan folder `models/` berisi file `.pkl`.")
    st.stop()

crop_list = sorted(crop_profiles.keys(), key=format_crop)

# 3. Antarmuka Web (UI) Utama
st.title("🌱 Sistem Rekomendasi Tanaman Presisi")
st.markdown(
    "Pilih model prediksi dan tanaman yang ingin ditanam, lalu masukkan kondisi tanah saat ini "
    "untuk membandingkannya dengan kondisi ideal."
)
st.divider()

# Pemilihan Model & Tanaman Target
top_col1, top_col2 = st.columns(2)
with top_col1:
    selected_model_label = st.selectbox("🤖 Pilih Model", options=list(AVAILABLE_MODELS.keys()))
with top_col2:
    target_crop = st.selectbox(
        "🌾 Tanaman yang Ingin Ditanam",
        options=crop_list,
        format_func=format_crop,
        index=crop_list.index("rice") if "rice" in crop_list else 0,
    )

model_file, scaler_file = AVAILABLE_MODELS[selected_model_label]
try:
    model, scaler = load_model(model_file, scaler_file)
except FileNotFoundError:
    st.error(f"⚠️ File `{model_file}` atau `{scaler_file}` tidak ditemukan di folder `models/`.")
    st.stop()

belum_tahu_tanah = st.checkbox("Saya belum tahu kondisi tanah saat ini (tampilkan rekomendasi tanah ideal)")

# Input Kandungan Tanah & Kondisi Lingkungan (disembunyikan jika petani belum tahu kondisi tanah)
if not belum_tahu_tanah:
    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🧪 Kandungan Tanah")
        N = st.number_input("Rasio Nitrogen (N) [0 – 140]", min_value=0.0, max_value=140.0, value=50.0, step=1.0)
        P = st.number_input("Rasio Fosfor (P) [5 – 145]", min_value=5.0, max_value=145.0, value=50.0, step=1.0)
        K = st.number_input("Rasio Kalium (K) [5 – 205]", min_value=5.0, max_value=205.0, value=50.0, step=1.0)
        ph = st.number_input("Nilai pH Tanah [3.5 – 10.0]", min_value=3.5, max_value=10.0, value=6.5, step=0.1)

    with col2:
        st.subheader("🌤️ Kondisi Lingkungan")
        temp = st.number_input("Suhu (°C) [8 – 45]", min_value=8.0, max_value=45.0, value=25.0, step=0.1)
        humidity = st.number_input("Kelembaban (%) [14 – 100]", min_value=14.0, max_value=100.0, value=70.0, step=1.0)
        rainfall = st.number_input("Curah Hujan (mm) [20 – 300]", min_value=20.0, max_value=300.0, value=100.0, step=1.0)

st.divider()

# 4. Tombol Aksi & Hasil
button_label = "📋 Lihat Rekomendasi Tanah Ideal" if belum_tahu_tanah else "🔍 Rekomendasikan & Bandingkan Tanah"

if st.button(button_label, width="stretch"):
    target_profile = crop_profiles[target_crop]

    if belum_tahu_tanah:
        # Mode Petani Belum Tahu Kondisi Tanah -> Rekomendasi Tanah Ideal
        st.info(
            f"📌 Berikut rekomendasi kondisi tanah dan lingkungan ideal untuk menanam **{format_crop(target_crop)}**:"
        )

        rows = []
        for feat in ["N", "P", "K", "ph", "temperature", "humidity", "rainfall"]:
            stats = target_profile[feat]
            rows.append(
                {
                    "Parameter": FEATURE_LABELS[feat],
                    "Target Ideal": round(stats["mean"], 2),
                    "Minimum": round(stats["min"], 2),
                    "Maksimum": round(stats["max"], 2),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    else:
        # Mode Perbandingan Kondisi Tanah Saat Ini vs Ideal + Prediksi Model ML
        current_values = {
            "N": N,
            "P": P,
            "K": K,
            "temperature": temp,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall,
        }
        user_input = pd.DataFrame([[current_values[f] for f in FEATURES]], columns=FEATURES)

        try:
            user_input_scaled = scaler.transform(user_input)
            hasil_prediksi = str(model.predict(user_input_scaled)[0]).lower()

            if hasil_prediksi == target_crop:
                st.success(
                    f"🎉 Kondisi tanah saat ini cocok untuk menanam **{format_crop(target_crop)}** "
                    f"(diprediksi oleh **{selected_model_label}**)."
                )
            else:
                st.warning(
                    f"⚠️ Berdasarkan **{selected_model_label}**, kondisi tanah saat ini secara alami paling cocok untuk "
                    f"**{format_crop(hasil_prediksi)}**. Jika tetap ingin menanam **{format_crop(target_crop)}**, "
                    f"lihat perbandingan kondisi saat ini dengan kondisi ideal di bawah ini:"
                )

            rows = []
            for feat in ["N", "P", "K", "ph", "temperature", "humidity", "rainfall"]:
                val = current_values[feat]
                stats = target_profile[feat]
                diff = val - stats["mean"]

                if stats["min"] <= val <= stats["max"]:
                    status = "✅ Ideal"
                elif val < stats["min"]:
                    status = "⬇️ Kurang"
                else:
                    status = "⬆️ Berlebih"

                rows.append(
                    {
                        "Parameter": FEATURE_LABELS[feat],
                        "Saat Ini": round(val, 2),
                        "Ideal": round(stats["mean"], 2),
                        "Min – Maks Ideal": f"{stats['min']:.1f} – {stats['max']:.1f}",
                        "Selisih": f"{diff:+.2f}",
                        "Status": status,
                    }
                )

            st.subheader(f"📊 Perbandingan Tanah untuk {format_crop(target_crop)}")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses data: {e}")
