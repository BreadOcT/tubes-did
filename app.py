import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# 1. Konfigurasi Halaman
st.set_page_config(page_title="Rekomendasi Tanaman", page_icon="🌱", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "pynbCxv" / "models_improved"
CSV_PATH = BASE_DIR / "pynbCxv" / "Crop_recommendation.csv"

AVAILABLE_MODELS = {
    "Ensemble (DT + SVM + MLP + KNN)": ("Ensemble.pkl", "Scaler_Ensemble.pkl"),
    "SVM (Support Vector Machine)": ("SVM.pkl", "Scaler_SVM.pkl"),
    "Neural Network (MLP)": ("MLP.pkl", "Scaler_MLP.pkl"),
    "DT (Decision Tree)": ("DT.pkl", "Scaler_DT.pkl"),
    "KNN (K-Nearest Neighbors)": ("KNN.pkl", "Scaler_KNN.pkl"),
}

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
DISPLAY_ORDER = ["N", "P", "K", "ph", "temperature", "humidity", "rainfall"]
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


# 2. Fungsi Memuat Model (dengan fallback otomatis jika versi scikit-learn di server berbeda)
@st.cache_resource
def _train_fallback_models():
    """Melatih ulang model dengan hyperparameter terbaik dari notebook jika file .pkl tidak kompatibel antar versi scikit-learn."""
    df = pd.read_csv(CSV_PATH)
    X = df[FEATURES]
    y = df["label"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)

    dt = DecisionTreeClassifier(
        max_depth=12, min_samples_split=4, min_samples_leaf=2, random_state=42
    ).fit(X_train_scaled, y_train)
    svm = SVC(C=10, kernel="linear", random_state=42).fit(X_train_scaled, y_train)
    mlp = MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="relu",
        alpha=0.001,
        max_iter=600,
        random_state=42,
    ).fit(X_train_scaled, y_train)
    knn = KNeighborsClassifier(
        n_neighbors=5, weights="uniform", metric="manhattan"
    ).fit(X_train_scaled, y_train)

    ensemble = VotingClassifier(
        estimators=[
            ("dt", DecisionTreeClassifier(max_depth=12, min_samples_split=4, min_samples_leaf=2, random_state=42)),
            ("svm", CalibratedClassifierCV(SVC(C=10, kernel="linear", random_state=42), ensemble=False)),
            ("nn", MLPClassifier(hidden_layer_sizes=(64,), activation="relu", alpha=0.001, max_iter=600, random_state=42)),
            ("knn", KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="manhattan")),
        ],
        voting="soft",
    ).fit(X_train_scaled, y_train)

    return {
        "Ensemble.pkl": (ensemble, scaler),
        "SVM.pkl": (svm, scaler),
        "MLP.pkl": (mlp, scaler),
        "DT.pkl": (dt, scaler),
        "KNN.pkl": (knn, scaler),
    }


@st.cache_resource
def load_model(model_filename: str, scaler_filename: str):
    model_path = MODELS_DIR / model_filename
    scaler_path = MODELS_DIR / scaler_filename

    try:
        with open(model_path, "rb") as file_model:
            model = pickle.load(file_model)
        with open(scaler_path, "rb") as file_scaler:
            scaler = pickle.load(file_scaler)
        return model, scaler
    except Exception:
        # Fallback aman jika terjadi ketidakcocokan versi scikit-learn / numpy di Streamlit Cloud
        fallback_models = _train_fallback_models()
        return fallback_models[model_filename]


@st.cache_data
def load_crop_profiles():
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
    else:
        knn_model, knn_scaler = load_model("KNN.pkl", "Scaler_KNN.pkl")
        X_orig = knn_scaler.inverse_transform(knn_model._fit_X)
        df = pd.DataFrame(X_orig, columns=list(knn_scaler.feature_names_in_))
        df["label"] = knn_model.classes_[knn_model._y]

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
except Exception as e:
    st.error(f"⚠️ Gagal memuat data profil tanaman: {e}")
    st.stop()

crop_list = sorted(crop_profiles.keys(), key=format_crop)

# 3. Antarmuka Web (UI) Utama — Langkah 1: Input Kondisi Tanah & Lingkungan
st.title("🌱 Sistem Rekomendasi Tanaman Presisi")
st.markdown(
    "Masukkan kondisi kandungan tanah dan lingkungan saat ini untuk mengetahui tanaman yang paling cocok, "
    "lalu bandingkan dengan kebutuhan ideal tanaman yang sebenarnya ingin Anda tanam."
)
st.divider()

selected_model_label = st.selectbox("🤖 Pilih Model Prediksi", options=list(AVAILABLE_MODELS.keys()))
model_file, scaler_file = AVAILABLE_MODELS[selected_model_label]

try:
    model, scaler = load_model(model_file, scaler_file)
except Exception as e:
    st.error(f"⚠️ Gagal memuat model `{model_file}`: {e}")
    st.stop()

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

# 4. Langkah 2: Proses Prediksi Berdasarkan Kondisi Tanah yang Diinput
if st.button("🔍 Rekomendasikan Tanaman", width="stretch"):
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
        st.session_state["prediction_result"] = {
            "predicted_crop": hasil_prediksi,
            "model_label": selected_model_label,
            "input_values": current_values,
        }
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses data: {e}")

# 5. Tampilkan Hasil Prediksi & Langkah 3: Perbandingan dengan Tanaman yang Ingin Ditanam
if "prediction_result" in st.session_state:
    result = st.session_state["prediction_result"]
    predicted_crop = result["predicted_crop"]
    used_model = result["model_label"]
    saved_inputs = result["input_values"]

    st.success(
        f"🎉 Berdasarkan kondisi tanah & lingkungan yang Anda masukkan (model **{used_model}**), "
        f"tanaman yang paling ideal untuk ditanam adalah: **{format_crop(predicted_crop)}**"
    )

    st.divider()
    st.subheader("🌾 Ingin Menanam Tanaman Lain? Bandingkan di Sini")
    st.markdown(
        f"Kondisi tanah Anda saat ini paling cocok untuk **{format_crop(predicted_crop)}**. "
        "Pilih tanaman yang sebenarnya ingin Anda tanam di bawah ini untuk melihat perbandingan "
        "kondisi tanah saat ini dengan kondisi idealnya:"
    )

    default_idx = crop_list.index(predicted_crop) if predicted_crop in crop_list else 0
    target_crop = st.selectbox(
        "Pilih Tanaman yang Sebenarnya Ingin Ditanam",
        options=crop_list,
        format_func=format_crop,
        index=default_idx,
    )

    target_profile = crop_profiles[target_crop]
    rows = []
    for feat in DISPLAY_ORDER:
        val = saved_inputs[feat]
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
                "Kondisi Saat Ini": round(val, 2),
                "Ideal": round(stats["mean"], 2),
                "Min – Maks Ideal": f"{stats['min']:.1f} – {stats['max']:.1f}",
                "Selisih": f"{diff:+.2f}",
                "Status": status,
            }
        )

    if target_crop == predicted_crop:
        st.info(
            f"✅ Anda memilih **{format_crop(target_crop)}**, yang sesuai dengan hasil rekomendasi model. "
            "Berikut detail perbandingan tanah Anda dengan rentang idealnya:"
        )
    else:
        st.warning(
            f"📌 Jika Anda ingin menanam **{format_crop(target_crop)}** (bukan **{format_crop(predicted_crop)}**), "
            "berikut perbandingan kondisi tanah Anda saat ini dengan kondisi ideal yang dibutuhkan:"
        )

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
