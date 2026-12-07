
import streamlit as st
import joblib
import os
import csv
import matplotlib.pyplot as plt
from collections import Counter

# ==================================================
# 1. KONFIGURASI
# ==================================================

st.set_page_config(
    page_title="Sistem Prediksi Kepuasan Pelanggan",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "models", "fitur_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "dataset_gabungan.csv")
EVALUATION_PATH = os.path.join(BASE_DIR, "models", "hasil_evaluasi_model.csv")
CONFUSION_PATH = os.path.join(BASE_DIR, "models", "confusion_matrix.csv")


# ==================================================
# 2. MEMUAT MODEL DAN DATA
# ==================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    fitur = joblib.load(FEATURE_PATH)
    return model, fitur


@st.cache_data
def load_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


@st.cache_data
def load_confusion_matrix(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))

    if len(rows) < 2:
        raise ValueError("File confusion matrix kosong atau tidak valid.")

    labels = rows[0][1:]
    matrix = [[int(value) for value in row[1:]] for row in rows[1:]]
    return labels, matrix


required_files = [
    MODEL_PATH,
    FEATURE_PATH,
    DATA_PATH,
    EVALUATION_PATH,
    CONFUSION_PATH
]

for path in required_files:
    if not os.path.exists(path):
        st.error(f"File tidak ditemukan: {path}")
        st.stop()

try:
    model, fitur = load_model()
    data = load_csv(DATA_PATH)
    hasil_evaluasi = load_csv(EVALUATION_PATH)
    labels_cm, cm = load_confusion_matrix(CONFUSION_PATH)
except Exception as error:
    st.error(f"Gagal memuat data atau model: {error}")
    st.stop()

if not data:
    st.error("Dataset gabungan kosong.")
    st.stop()

kolom_wajib = {
    "waktu_persetujuan_jam",
    "waktu_pengiriman_jam",
    "selisih_estimasi_hari",
    "kategori_kepuasan"
}

if not kolom_wajib.issubset(data[0].keys()):
    st.error("Kolom dataset tidak sesuai dengan fitur yang dibutuhkan.")
    st.stop()

if not hasil_evaluasi:
    st.error("File evaluasi model tidak memiliki hasil.")
    st.stop()

distribusi = Counter(row["kategori_kepuasan"] for row in data)
total_data = len(data)

evaluasi = hasil_evaluasi[-1]
akurasi = float(evaluasi["Accuracy"]) * 100
precision = float(evaluasi["Macro Precision"])
recall = float(evaluasi["Macro Recall"])
f1 = float(evaluasi["Macro F1-score"])


# ==================================================
# 3. DESAIN APLIKASI - TEMA PUTIH
# ==================================================

st.markdown("""
<style>

/* LATAR UTAMA */

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background-color: #FFFFFF !important;
    color: #263247 !important;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1450px;
    padding: 2rem 2.5rem;
}

/* HEADER */

header[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background-color: #FFFFFF !important;
    box-shadow: none !important;
}

/* SIDEBAR */

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background-color: #FFFFFF !important;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #E5E9F0 !important;
}

[data-testid="stSidebar"] .block-container {
    padding: 2rem 1.1rem;
}

[data-testid="stSidebar"] h2 {
    color: #1E3A5F !important;
}

[data-testid="stSidebar"] p {
    color: #52627A !important;
}

/* JUDUL DAN TEKS */

h1, h2, h3, h4, p, label {
    color: #263247;
}

/* NAVIGASI SIDEBAR */

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background-color: #FFFFFF !important;
    border: 1px solid transparent !important;
    border-radius: 9px !important;
    padding: 10px 12px !important;
    color: #475467 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: #475467 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background-color: #EAF1FF !important;
    border: 1px solid #C9D9F5 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
    color: #1D4ED8 !important;
    font-weight: 600 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background-color: #F4F7FC !important;
    border-color: #E5E9F0 !important;
}

/* KARTU METRIK */

[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    color: #263247 !important;
    border: 1px solid #E5E9F0 !important;
    border-radius: 12px !important;
    padding: 18px 20px !important;
    min-height: 115px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #263247 !important;
}

/* PANEL */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E5E9F0 !important;
    border-radius: 13px !important;
}

/* SEMUA KOTAK ALERT MENJADI PUTIH */

[data-testid="stAlert"] {
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    color: #263247 !important;
    border: 1px solid #E5E9F0 !important;
    border-left: 1px solid #E5E9F0 !important;
    border-radius: 9px !important;
    box-shadow: none !important;
}

[data-testid="stAlert"] > div,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    background-color: #FFFFFF !important;
    color: #52627A !important;
}

/* KOTAK INFORMASI RANDOM FOREST */

div[data-testid="stAlert"] {
    background-color: #FFFFFF !important;
    border-color: #E5E9F0 !important;
}

/* TOMBOL */

div.stButton > button {
    background-color: #FFFFFF !important;
    color: #263247 !important;
    border: 1px solid #D8E0EB !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    min-height: 43px;
}

div.stButton > button:hover {
    background-color: #EAF1FF !important;
    color: #1D4ED8 !important;
    border-color: #2563EB !important;
}

/* INPUT */

div[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    color: #263247 !important;
    border-radius: 7px !important;
}

/* GARIS DAN FOOTER */

hr {
    border-color: #E5E9F0 !important;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 📊 Sistem Cerdas")
    st.caption("CUSTOMER SATISFACTION ANALYTICS")
    st.divider()

    st.markdown("**MENU UTAMA**")

    halaman = st.radio(
        "Navigasi",
        ["Dashboard", "Analisis Model", "Prediksi"],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("**INFORMASI SISTEM**")
    st.caption("Algoritma: Random Forest")
    st.caption("Dataset: Olist + Dataset Pelanggan")
    st.caption(f"Total data: {total_data:,}")

    st.divider()
    st.caption("Sistem Prediksi Kepuasan Pelanggan")
    st.caption("Machine Learning Project")


# ==================================================
# 5. HEADER UTAMA
# ==================================================

st.title("Sistem Prediksi Kepuasan Pelanggan")
st.caption("E-Commerce Menggunakan Machine Learning")
st.divider()


# ==================================================
# 6. DASHBOARD
# ==================================================

if halaman == "Dashboard":

    st.subheader("Dashboard")
    st.caption("Ringkasan data dan performa sistem prediksi pelanggan.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Dataset", f"{total_data:,}")
    c2.metric("Akurasi Model", f"{akurasi:.2f}%")
    c3.metric("Jumlah Fitur", str(len(fitur)))
    c4.metric("Kategori Kepuasan", str(len(distribusi)))

    st.write("")

    kategori = ["Puas", "Netral", "Tidak Puas"]
    jumlah = [distribusi.get(k, 0) for k in kategori]

    kiri, kanan = st.columns([1.5, 1], gap="large")

    # GRAFIK BATANG

    with kiri:

        with st.container(border=True):

            st.markdown("### Distribusi Kepuasan Pelanggan")
            st.caption("Jumlah data berdasarkan kategori.")

            fig, ax = plt.subplots(figsize=(8, 4))

            bars = ax.bar(kategori, jumlah, width=0.5)

            ax.set_ylabel("Jumlah Pelanggan")
            ax.set_ylim(0, max(jumlah) * 1.18 if max(jumlah) else 1)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)

            ax.bar_label(
                bars,
                labels=[f"{v:,}" for v in jumlah],
                padding=5
            )

            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    # GRAFIK DONAT

    with kanan:

        with st.container(border=True):

            st.markdown("### Komposisi Pelanggan")
            st.caption("Persentase kategori kepuasan.")

            fig, ax = plt.subplots(figsize=(6, 4))

            if sum(jumlah) > 0:

                wedges, _, _ = ax.pie(
                    jumlah,
                    labels=None,
                    autopct="%1.1f%%",
                    startangle=90,
                    pctdistance=0.78,
                    wedgeprops={
                        "width": 0.38,
                        "edgecolor": "white",
                        "linewidth": 2
                    }
                )

                ax.legend(
                    wedges,
                    kategori,
                    loc="lower center",
                    bbox_to_anchor=(0.5, -0.12),
                    ncol=2,
                    frameon=False,
                    fontsize=9
                )

            ax.set_aspect("equal")
            fig.tight_layout()

            st.pyplot(fig, width="stretch")
            plt.close(fig)

    st.write("")

    # TABEL DISTRIBUSI

    with st.container(border=True):

        st.markdown("### Ringkasan Data Kepuasan")
        st.caption("Distribusi kategori pada dataset gabungan.")

        header = st.columns([2, 2, 2])

        header[0].markdown("**Kategori**")
        header[1].markdown("**Jumlah Data**")
        header[2].markdown("**Persentase**")

        st.divider()

        for nama in kategori:

            nilai = distribusi.get(nama, 0)
            persen = nilai / total_data * 100 if total_data else 0

            cols = st.columns([2, 2, 2])

            cols[0].write(nama)
            cols[1].write(f"{nilai:,}")
            cols[2].write(f"{persen:.2f}%")

    st.write("")

    # INFORMASI SISTEM

    with st.container(border=True):

        st.markdown("### Informasi Sistem")

        col1, col2 = st.columns(2)

        with col1:

            st.write("**Metode**")
            st.write("Knowledge Based - Learning")

            st.write("**Algoritma**")
            st.write("Random Forest Classifier")

        with col2:

            st.write("**Dataset**")
            st.write(
                "Brazilian E-Commerce Public Dataset by Olist "
                "+ Dataset Pelanggan Tambahan"
            )

            st.write("**Tujuan**")
            st.write("Memprediksi kategori kepuasan pelanggan.")


# ==================================================
# 7. ANALISIS MODEL
# ==================================================

elif halaman == "Analisis Model":

    st.subheader("Analisis dan Evaluasi Model")
    st.caption("Evaluasi Random Forest menggunakan dataset gabungan.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{akurasi:.2f}%")
    c2.metric("Precision", f"{precision:.4f}")
    c3.metric("Recall", f"{recall:.4f}")
    c4.metric("F1-score", f"{f1:.4f}")

    st.write("")

    # GRAFIK RANDOM FOREST

    with st.container(border=True):

        st.markdown("### Performa Random Forest")

        fig, ax = plt.subplots(figsize=(9, 3.5))

        bars = ax.barh(
            ["Random Forest Oversampling"],
            [akurasi],
            height=0.5
        )

        ax.set_xlabel("Accuracy (%)")
        ax.set_xlim(0, 100)
        ax.invert_yaxis()

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

        ax.bar_label(
            bars,
            fmt="%.2f%%",
            padding=6
        )

        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.write("")

    # TABEL EVALUASI

    with st.container(border=True):

        st.markdown("### Tabel Evaluasi Model")

        cols = st.columns([2.5, 1, 1, 1, 1.1])

        cols[0].markdown("**Nama Model**")
        cols[1].markdown("**Accuracy**")
        cols[2].markdown("**Precision**")
        cols[3].markdown("**Recall**")
        cols[4].markdown("**F1-score**")

        st.divider()

        for row in hasil_evaluasi:

            cols = st.columns([2.5, 1, 1, 1, 1.1])

            cols[0].write(row["Nama Model"])
            cols[1].write(f"{float(row['Accuracy']) * 100:.2f}%")
            cols[2].write(f"{float(row['Macro Precision']):.4f}")
            cols[3].write(f"{float(row['Macro Recall']):.4f}")
            cols[4].write(f"{float(row['Macro F1-score']):.4f}")

    st.write("")

    # CONFUSION MATRIX

    with st.container(border=True):

        st.markdown("### Confusion Matrix")
        st.caption("Hasil prediksi terhadap data testing.")

        fig, ax = plt.subplots(figsize=(7, 5))

        im = ax.imshow(cm, cmap="Blues")

        ax.set_xticks(range(len(labels_cm)))
        ax.set_yticks(range(len(labels_cm)))

        ax.set_xticklabels(labels_cm)
        ax.set_yticklabels(labels_cm)

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        for i in range(len(cm)):
            for j in range(len(cm[i])):

                ax.text(
                    j,
                    i,
                    f"{cm[i][j]:,}",
                    ha="center",
                    va="center",
                    color="black"
                )

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()

        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.info(
        f"Random Forest menghasilkan akurasi {akurasi:.2f}% "
        f"dengan Macro F1-score {f1:.4f}."
    )

    st.warning(
        "Perhatikan bahwa performa kelas Netral masih rendah. "
        "Akurasi keseluruhan tidak menggambarkan kemampuan model "
        "secara merata pada setiap kategori."
    )


# ==================================================
# 8. PREDIKSI
# ==================================================

elif halaman == "Prediksi":

    st.subheader("Prediksi Kepuasan Pelanggan")
    st.caption("Masukkan informasi waktu pesanan untuk mendapatkan prediksi.")

    kiri, kanan = st.columns([1.5, 1], gap="large")

    # FORM INPUT

    with kiri:

        with st.container(border=True):

            st.markdown("### Input Data Pesanan")

            waktu_persetujuan = st.number_input(
                "Waktu Persetujuan Pesanan (jam)",
                min_value=0.0,
                max_value=1000.0,
                value=2.0,
                step=0.1
            )

            waktu_pengiriman = st.number_input(
                "Waktu Pengiriman Pesanan (jam)",
                min_value=0.0,
                max_value=2000.0,
                value=100.0,
                step=1.0
            )

            selisih_estimasi = st.number_input(
                "Selisih Estimasi Pengiriman (hari)",
                min_value=-100.0,
                max_value=500.0,
                value=-5.0,
                step=1.0,
                help="Nilai negatif berarti pesanan tiba lebih cepat."
            )

            st.caption(
                "Gunakan jam untuk waktu dan hari untuk selisih estimasi."
            )

            tombol = st.button(
                "Prediksi Kepuasan Pelanggan",
                type="secondary",
                width="stretch"
            )

    # INFORMASI PREDIKSI

    with kanan:

        with st.container(border=True):

            st.markdown("### Informasi Prediksi")

            st.write(
                "Model menggunakan algoritma Random Forest "
                "dengan teknik oversampling."
            )

            st.write("**Dataset training:**")
            st.write(f"{total_data:,} data gabungan")

            st.write("**Fitur yang digunakan:**")
            st.write("1. Waktu persetujuan")
            st.write("2. Waktu pengiriman")
            st.write("3. Selisih estimasi pengiriman")

    # HASIL PREDIKSI

    if tombol:

        nilai_fitur = {
            "waktu_persetujuan_jam": waktu_persetujuan,
            "waktu_pengiriman_jam": waktu_pengiriman,
            "selisih_estimasi_hari": selisih_estimasi
        }

        input_data = [[
            nilai_fitur[nama]
            for nama in fitur
        ]]

        hasil = model.predict(input_data)[0]

        st.write("")

        with st.container(border=True):

            st.markdown("### Hasil Prediksi")

            if hasil == "Puas":
                st.success("Pelanggan diprediksi PUAS 😊")

            elif hasil == "Netral":
                st.info("Pelanggan diprediksi NETRAL 😐")

            else:
                st.warning("Pelanggan diprediksi TIDAK PUAS 😟")

            st.metric("Kategori Kepuasan", hasil)

            st.caption(
                "Hasil merupakan prediksi model Machine Learning, "
                "bukan kepastian penilaian pelanggan."
            )


# ==================================================
# 9. FOOTER
# ==================================================

st.divider()

st.markdown(
    "<div style='text-align:center; color:#8993A4; "
    "font-size:12px;'>"
    "Sistem Prediksi Kepuasan Pelanggan E-Commerce"
    "<br>Machine Learning - Random Forest"
    "</div>",
    unsafe_allow_html=True
)
