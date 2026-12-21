import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)

st.set_page_config(page_title="Analisis Penggunaan Fitur DND", layout="wide")

st.title("Analisis Pengaruh Penggunaan Fitur Do Not Disturb terhadap Fokus dan Produktivitas Mahasiswa Universitas Pembangunan Nasional 'Veteran' Jawa Timur")
st.caption("Eksplorasi data dan pemodelan klasifikasi untuk mengkaji penggunaan fitur Do Not Disturb (DND) dalam mendukung fokus dan produktivitas mahasiswa.")
st.markdown("""
Dashboard ini menyajikan eksplorasi data, evaluasi model, dan perbandingan tiga metode klasifikasi, yaitu **Logistic Regression**, **K-Nearest Neighbors (KNN)**, dan **Decision Tree**. Analisis ini bertujuan mengidentifikasi pola hubungan antara penggunaan fitur DND dengan fokus dan produktivitas mahasiswa.
""")

FILE_NAME = "Data Set Kelompok Doa Ibu FIKS.xlsx"
SHEET_NAME = "Form Responses 1"

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_excel(uploaded_file, sheet_name=SHEET_NAME)
    return pd.read_excel(FILE_NAME, sheet_name=SHEET_NAME)

uploaded = st.sidebar.file_uploader("Unggah dataset dalam format Excel (.xlsx)", type=["xlsx"])
try:
    df = load_data(uploaded)
except Exception as e:
    st.error("Dataset tidak ditemukan. Pastikan file Excel berada di folder yang sama dengan aplikasi atau unggah melalui panel di sebelah kiri.")
    st.exception(e)
    st.stop()

if df.shape[1] < 22:
    st.error("Struktur dataset belum sesuai. Dataset harus memiliki sekurang-kurangnya 22 kolom sesuai format analisis.")
    st.stop()

X_all = df.iloc[:, 7:21].copy()
y_raw = df.iloc[:, 21].copy()

numeric_positions = [0, 1, 2, 3, 7, 9]
X = X_all.iloc[:, numeric_positions].copy()
X.columns = [
    "Durasi fokus (jam)",
    "Durasi penggunaan perangkat (jam/hari)",
    "Frekuensi aktivasi fitur DND",
    "Durasi penggunaan fitur DND (jam)",
    "Frekuensi pemeriksaan notifikasi sebelum mengaktifkan DND",
    "Durasi fokus tanpa memeriksa notifikasi saat DND aktif (jam)"
]
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

y_raw = pd.to_numeric(y_raw, errors="coerce")
valid = y_raw.isin([1, 2, 3, 4, 5])
X = X.loc[valid].reset_index(drop=True)
y_raw = y_raw.loc[valid].reset_index(drop=True)
y = y_raw.map({1: 0, 2: 0, 3: 0, 4: 1, 5: 1}).astype(int)
labels = y.map({0: "Tidak Efektif", 1: "Efektif"})

preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

@st.cache_resource
def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    min_class = int(y_train.value_counts().min())
    n_splits = min(3, min_class)
    if n_splits < 2:
        raise ValueError("Jumlah anggota pada salah satu kelas terlalu sedikit untuk validasi silang.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    log_model = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ])
    log_model.fit(X_train, y_train)

    n_fold_train = len(X_train) - int(np.ceil(len(X_train) / n_splits))
    k_max = min(30, n_fold_train)
    k_values = [k for k in [3, 5, 7, 9, 11] if k <= k_max] or [1]
    knn_grid = GridSearchCV(
        Pipeline([
            ("preprocessing", clone(preprocessor)),
            ("classifier", KNeighborsClassifier())
        ]),
        {
            "classifier__n_neighbors": k_values,
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["euclidean", "manhattan"]
        },
        cv=cv, scoring="roc_auc", n_jobs=1, pre_dispatch=1
    )
    knn_grid.fit(X_train, y_train)
    knn_model = knn_grid.best_estimator_

    tree_grid = GridSearchCV(
        Pipeline([
            ("preprocessing", clone(preprocessor)),
            ("classifier", DecisionTreeClassifier(random_state=42))
        ]),
        {
            "classifier__criterion": ["gini", "entropy"],
            "classifier__max_depth": [2, 4, 6, None],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 4]
        },
        cv=cv, scoring="roc_auc", n_jobs=1, pre_dispatch=1
    )
    tree_grid.fit(X_train, y_train)
    tree_model = tree_grid.best_estimator_

    models = {
        "Logistic Regression (Baseline)": log_model,
        "KNN (Tuned)": knn_model,
        "Decision Tree (Tuned)": tree_model
    }

    metrics = {}
    predictions = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        predictions[name] = (pred, prob)
        metrics[name] = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-Score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob)
        }

    scoring = {"ROC-AUC": "roc_auc", "F1-Score": "f1", "Accuracy": "accuracy"}
    cv_scores = {}
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=StratifiedKFold(
            n_splits=min(3, int(y.value_counts().min())),
            shuffle=True, random_state=42
        ), scoring=scoring, n_jobs=1)
        cv_scores[name] = {
            "ROC-AUC": scores["test_ROC-AUC"].mean(),
            "F1-Score": scores["test_F1-Score"].mean(),
            "Accuracy": scores["test_Accuracy"].mean()
        }

    ranking = pd.DataFrame(cv_scores).T.sort_values(
        ["ROC-AUC", "F1-Score"], ascending=False
    )
    return X_train, X_test, y_train, y_test, models, metrics, predictions, ranking, knn_grid.best_params_, tree_grid.best_params_

try:
    (X_train, X_test, y_train, y_test, models, metrics, predictions,
     ranking, best_knn, best_tree) = train_models(X, y)
except Exception as e:
    st.error("Model belum dapat dilatih. Periksa kembali kelengkapan dataset dan distribusi setiap kategori target.")
    st.exception(e)
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Ringkasan Data", "Eksplorasi", "Evaluasi Model", "Perbandingan", "Prediksi"
])

with tab1:
    st.subheader("Ringkasan Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah responden", f"{len(df):,}")
    c2.metric("Data dianalisis", f"{len(X):,}")
    c3.metric("Variabel prediktor", f"{X.shape[1]}")
    st.info("Informasi identitas pribadi responden, seperti nama, NPM, dan nomor WhatsApp, tidak ditampilkan dalam dashboard ini.")
    dist = pd.DataFrame({
        "Frekuensi": y.map({0: "Tidak Efektif", 1: "Efektif"}).value_counts(),
        "Persentase (%)": (y.map({0: "Tidak Efektif", 1: "Efektif"}).value_counts(normalize=True) * 100).round(2)
    })
    left, right = st.columns(2)
    with left:
        st.markdown("**Distribusi kategori target**")
        st.dataframe(dist, use_container_width=True)
    with right:
        fig, ax = plt.subplots()
        y.map({0: "Tidak Efektif", 1: "Efektif"}).value_counts().plot(
            kind="bar", ax=ax
        )
        ax.set_xlabel("Kategori efektivitas")
        ax.set_ylabel("Jumlah responden")
        ax.set_title("Distribusi Kelas Target")
        st.pyplot(fig)
    st.markdown("**Kriteria pengelompokan kategori efektivitas**")
    st.write("- Skor 1–3: Tidak Efektif (kelas 0)")
    st.write("- Skor 4–5: Efektif (kelas 1)")
    st.markdown("**Pratinjau variabel penelitian**")
    st.dataframe(X.head(10), use_container_width=True)

with tab2:
    st.subheader("Eksplorasi Data")
    st.markdown("**Statistik deskriptif enam variabel penelitian**")
    st.dataframe(X.describe().T.round(2), use_container_width=True)
    selected = st.selectbox("Pilih variabel untuk melihat distribusinya", X.columns)
    fig, ax = plt.subplots()
    sns.histplot(X[selected].dropna(), kde=True, ax=ax)
    ax.set_title(f"Distribusi {selected}")
    st.pyplot(fig)
    fig, ax = plt.subplots()
    sns.boxplot(y=X[selected], ax=ax)
    ax.set_title(f"Boxplot {selected}")
    st.pyplot(fig)
    st.markdown("**Korelasi antarvariabel penelitian**")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(X.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

with tab3:
    st.subheader("Evaluasi Model pada Data Uji")
    model_name = st.selectbox("Pilih metode klasifikasi", list(models.keys()))
    model = models[model_name]
    y_pred, y_prob = predictions[model_name]
    m = metrics[model_name]
    cols = st.columns(5)
    for col, (metric, value) in zip(cols, m.items()):
        col.metric(metric, f"{value:.3f}")
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Tidak Efektif", "Efektif"],
                yticklabels=["Tidak Efektif", "Efektif"], ax=ax)
    ax.set_xlabel("Hasil prediksi")
    ax.set_ylabel("Kategori aktual")
    ax.set_title(f"Confusion Matrix - {model_name}")
    st.pyplot(fig)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - {model_name}")
    ax.legend()
    ax.grid(alpha=.3)
    st.pyplot(fig)
    st.markdown("**Laporan Klasifikasi (Classification Report)**")
    st.code(classification_report(
        y_test, y_pred, labels=[0, 1],
        target_names=["Tidak Efektif", "Efektif"], zero_division=0
    ))
    if model_name == "KNN (Tuned)":
        st.write("Kombinasi parameter terbaik untuk KNN:", best_knn)
    elif model_name == "Decision Tree (Tuned)":
        st.write("Kombinasi parameter terbaik untuk Decision Tree:", best_tree)

with tab4:
    st.subheader("Perbandingan Kinerja Metode Klasifikasi")
    st.markdown("**Metrik pada data testing (70:30)**")
    st.dataframe(pd.DataFrame(metrics).T.round(4), use_container_width=True)
    st.markdown("**Peringkat model berdasarkan rata-rata validasi silang (cross-validation)**")
    st.dataframe(ranking.round(4), use_container_width=True)
    best_name = ranking.index[0]
    st.success(f"Model dengan nilai rata-rata ROC-AUC tertinggi pada validasi silang: {best_name}")
    fig, ax = plt.subplots()
    for name, (pred, prob) in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Perbandingan ROC Curve")
    ax.legend()
    ax.grid(alpha=.3)
    st.pyplot(fig)
    tree = models["Decision Tree (Tuned)"].named_steps["classifier"]
    st.markdown("**Tingkat kepentingan variabel pada model Decision Tree**")
    importance = pd.Series(tree.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots()
    importance.plot(kind="barh", ax=ax)
    ax.set_xlabel("Tingkat kepentingan")
    st.pyplot(fig)
    st.caption(f"Kedalaman pohon: {tree.get_depth()} | Jumlah simpul daun: {tree.get_n_leaves()}")

with tab5:
    st.subheader("Simulasi Prediksi Kategori Efektivitas")
    st.write("Masukkan nilai keenam variabel berikut untuk memperoleh prediksi kategori efektivitas berdasarkan model yang dipilih.")
    values = {}
    defaults = X.median()
    col1, col2 = st.columns(2)
    for i, feature in enumerate(X.columns):
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            values[feature] = st.number_input(
                feature, min_value=0.0, value=float(defaults[feature]),
                step=1.0, key=f"input_{i}"
            )
    chosen = st.selectbox("Pilih metode klasifikasi", list(models.keys()), key="predict_model")
    if st.button("Jalankan Prediksi", type="primary"):
        sample = pd.DataFrame([values], columns=X.columns)
        prediction = int(models[chosen].predict(sample)[0])
        probability = float(models[chosen].predict_proba(sample)[0, 1])
        if prediction == 1:
            st.success("Kategori prediksi: Efektif")
        else:
            st.warning("Kategori prediksi: Tidak Efektif")
        st.metric("Probabilitas kategori Efektif", f"{probability*100:.2f}%")
        st.caption("Hasil prediksi menggambarkan pola yang dipelajari model dari data penelitian dan bukan merupakan kepastian untuk setiap individu.")

st.sidebar.markdown("---")
st.sidebar.caption("Kelompok Doa Ibu | Analisis Klasifikasi")
