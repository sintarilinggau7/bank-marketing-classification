import io
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# ------------------------------------------------------------------
# KONFIGURASI (ubah sesuai kelompok Anda)
# ------------------------------------------------------------------
JUDUL = "Prediksi Langganan Deposito Nasabah Bank"
LABEL_TUGAS = "TUGAS MACHINE LEARNING · KLASIFIKASI"
ANGGOTA = [
    ("Putra Tri Mei data syukurin zalukhu", "241011403267"),
    ("Andhika Ahmad Sadewa", "241011402085"),
    ("Sintari", "241011400677"),
]
TEAL = "#2dd4bf"

st.set_page_config(page_title="Bank Marketing", page_icon="🏦", layout="wide")

st.markdown(
    f"""
<style>
.hero {{background: linear-gradient(135deg,#0f766e 0%,#14b8a6 100%);
  border-radius:18px; padding:32px 36px; margin-bottom:22px;}}
.hero .tag {{color:#fcd34d; font-size:11px; letter-spacing:.14em; font-weight:700;}}
.hero h1 {{color:#fff; margin:6px 0 10px 0; padding:0; font-size:2.1rem;}}
.hero p {{color:#e6fffb; max-width:760px; margin-bottom:16px;}}
.pill {{display:inline-block; border:1px solid rgba(255,255,255,.55); color:#fff;
  border-radius:999px; padding:3px 14px; font-size:12px; margin-right:8px;}}
.kpi {{background:#101f26; border-top:3px solid {TEAL}; border-radius:10px;
  padding:14px 18px;}}
.kpi .l {{color:#9bb4b8; font-size:11px; letter-spacing:.1em; font-weight:600;}}
.kpi .v {{color:#fff; font-size:1.9rem; font-weight:700;}}
.member {{background:#101f26; border:1px solid #1d3540; border-radius:10px;
  padding:12px 16px;}}
.member b {{color:#fff;}} .member span {{color:#7f9aa0; font-size:11px;}}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# DATA
# ------------------------------------------------------------------
@st.cache_data
def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw), sep=None, engine="python")


def get_df() -> pd.DataFrame:
    up = st.session_state.get("upload")
    if up is not None:
        df = read_csv_bytes(up.getvalue())
    elif os.path.exists("bank.csv"):
        with open("bank.csv", "rb") as f:
            df = read_csv_bytes(f.read())
    else:
        st.warning("Dataset belum ada. Unggah CSV di sidebar atau letakkan `bank.csv` di repository.")
        st.stop()
    tcol = next((c for c in ("y", "deposit") if c in df.columns), None)
    if tcol is None:
        st.error("Kolom target `y` / `deposit` tidak ditemukan.")
        st.stop()
    df = df.copy()
    df["target"] = (df[tcol].astype(str).str.lower() == "yes").astype(int)
    return df.drop(columns=[tcol])


def feature_cols(df, drop_duration):
    cols = [c for c in df.columns if c != "target"]
    if drop_duration and "duration" in cols:
        cols.remove("duration")
    return cols


def prepare(df, drop_duration):
    X = pd.get_dummies(df[feature_cols(df, drop_duration)], drop_first=True)
    return X, df["target"]


@st.cache_data(show_spinner="Melatih model...")
def train(df, model_name, drop_duration):
    X, y = prepare(df, drop_duration)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    if model_name == "Random Forest":
        model = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42,
                                       class_weight="balanced", n_jobs=-1)
    else:
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    return {
        "model": model, "columns": list(X.columns),
        "acc": accuracy_score(yte, pred), "f1": f1_score(yte, pred),
        "auc": roc_auc_score(yte, proba), "cm": confusion_matrix(yte, pred),
    }


def kpi(label, value):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>'


# ------------------------------------------------------------------
# HALAMAN
# ------------------------------------------------------------------
def beranda():
    df = get_df()
    st.markdown(
        f"""<div class="hero"><div class="tag">{LABEL_TUGAS}</div>
        <h1>{JUDUL}</h1>
        <p>Nasabah mana yang lebih besar peluangnya berlangganan deposito berjangka?
        Proyek ini menjawabnya dengan model klasifikasi pada {len(df):,} data kampanye
        telemarketing bank, berdasarkan profil nasabah dan riwayat kontak.</p>
        <span class="pill">EDA</span><span class="pill">Preprocessing</span>
        <span class="pill">Klasifikasi</span><span class="pill">Streamlit</span></div>""",
        unsafe_allow_html=True,
    )
    pos = df["target"].mean() * 100
    cols = st.columns(4)
    for c, (l, v) in zip(cols, [
        ("JUMLAH NASABAH", f"{len(df):,}"),
        ("FITUR MODEL", f"{df.shape[1] - 1}"),
        ("DATA KOSONG", f"{int(df.isna().sum().sum()):,}"),
        ("YA / TIDAK", f"{pos:.0f}% / {100 - pos:.0f}%"),
    ]):
        c.markdown(kpi(l, v), unsafe_allow_html=True)

    st.subheader("Anggota Kelompok")
    for c, (n, nim) in zip(st.columns(len(ANGGOTA)), ANGGOTA):
        c.markdown(f'<div class="member"><b>{n}</b><br><span>{nim}</span></div>',
                   unsafe_allow_html=True)

    st.subheader("Gambaran singkat")
    st.dataframe(df.head(10), use_container_width=True)


def tentang():
    df = get_df()
    st.title("Tentang Dataset")
    st.write("Dataset **Bank Marketing** berisi hasil kampanye telemarketing sebuah bank. "
             "Target: apakah nasabah berlangganan deposito berjangka (`yes`/`no`).")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Tipe data per kolom**")
        st.dataframe(df.dtypes.astype(str).rename("tipe"), use_container_width=True)
    with c2:
        st.markdown("**Statistik numerik**")
        st.dataframe(df.describe().T, use_container_width=True)
    unk = {c: int((df[c] == "unknown").sum()) for c in df.select_dtypes("object")}
    unk = {k: v for k, v in unk.items() if v}
    if unk:
        st.markdown("**Nilai `unknown` (dianggap kategori tersendiri)**")
        st.dataframe(pd.Series(unk, name="jumlah"), use_container_width=True)


def eda():
    df = get_df()
    st.title("Eksplorasi Data (EDA)")
    t1, t2, t3 = st.tabs(["Distribusi numerik", "Kategori vs target", "Korelasi"])
    num = [c for c in df.select_dtypes("number").columns if c != "target"]
    cat = list(df.select_dtypes("object").columns)
    with t1:
        col = st.selectbox("Kolom numerik", num)
        st.plotly_chart(px.histogram(df, x=col, color=df["target"].map({0: "no", 1: "yes"}),
                                     barmode="overlay", opacity=.7,
                                     color_discrete_sequence=["#64748b", TEAL]),
                        use_container_width=True)
    with t2:
        col = st.selectbox("Kolom kategori", cat)
        rate = df.groupby(col)["target"].mean().mul(100).reset_index().sort_values("target", ascending=False)
        st.plotly_chart(px.bar(rate, x=col, y="target", labels={"target": "% berlangganan"},
                               color_discrete_sequence=[TEAL]), use_container_width=True)
    with t3:
        corr = df[num + ["target"]].corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="Teal"),
                        use_container_width=True)


def preprocessing():
    df = get_df()
    st.title("Preprocessing")
    st.checkbox("Buang kolom `duration` (disarankan, karena baru diketahui setelah telepon selesai → data leakage)",
                value=True, key="drop_dur")
    X, y = prepare(df, st.session_state["drop_dur"])
    st.markdown("""
1. Kolom target `y` diubah menjadi 0 (no) / 1 (yes).
2. Kolom kategori diubah dengan **one-hot encoding** (`drop_first=True`).
3. Data dibagi **80% latih / 20% uji** (stratified).
4. Untuk Logistic Regression, fitur distandarisasi (`StandardScaler`).
    """)
    c1, c2 = st.columns(2)
    c1.markdown(kpi("JUMLAH FITUR SETELAH ENCODING", X.shape[1]), unsafe_allow_html=True)
    c2.markdown(kpi("JUMLAH BARIS", f"{X.shape[0]:,}"), unsafe_allow_html=True)
    st.dataframe(X.head(), use_container_width=True)


def modelling():
    df = get_df()
    st.title("Modelling & Evaluasi")
    name = st.radio("Model", ["Random Forest", "Logistic Regression"], horizontal=True)
    res = train(df, name, st.session_state.get("drop_dur", True))
    c = st.columns(3)
    c[0].markdown(kpi("AKURASI", f"{res['acc']:.3f}"), unsafe_allow_html=True)
    c[1].markdown(kpi("F1 (KELAS YES)", f"{res['f1']:.3f}"), unsafe_allow_html=True)
    c[2].markdown(kpi("ROC AUC", f"{res['auc']:.3f}"), unsafe_allow_html=True)
    l, r = st.columns(2)
    with l:
        cm = pd.DataFrame(res["cm"], index=["Aktual no", "Aktual yes"], columns=["Prediksi no", "Prediksi yes"])
        st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Teal",
                                  title="Confusion Matrix"), use_container_width=True)
    with r:
        m = res["model"]
        imp = (m.feature_importances_ if name == "Random Forest"
               else np.abs(m[-1].coef_[0]))
        top = pd.Series(imp, index=res["columns"]).nlargest(10).sort_values()
        st.plotly_chart(px.bar(top, orientation="h", title="10 fitur terpenting",
                               color_discrete_sequence=[TEAL]).update_layout(showlegend=False),
                        use_container_width=True)


def prediksi():
    df = get_df()
    st.title("Prediksi Satu Nasabah")
    drop = st.session_state.get("drop_dur", True)
    res = train(df, "Random Forest", drop)
    feats = feature_cols(df, drop)
    default = {c: (df[c].median() if df[c].dtype != "object" else df[c].mode()[0]) for c in feats}
    with st.form("form"):
        c1, c2, c3 = st.columns(3)
        row = dict(default)
        row["age"] = c1.slider("Usia", 18, 95, 40)
        row["job"] = c2.selectbox("Pekerjaan", sorted(df["job"].unique()))
        row["marital"] = c3.selectbox("Status", sorted(df["marital"].unique()))
        row["education"] = c1.selectbox("Pendidikan", sorted(df["education"].unique()))
        row["balance"] = c2.number_input("Saldo", value=int(df["balance"].median()))
        row["housing"] = c3.selectbox("KPR", sorted(df["housing"].unique()))
        row["loan"] = c1.selectbox("Pinjaman pribadi", sorted(df["loan"].unique()))
        row["contact"] = c2.selectbox("Kontak", sorted(df["contact"].unique()))
        row["campaign"] = c3.number_input("Jumlah kontak kampanye ini", 1, 60, 2)
        row["previous"] = c1.number_input("Kontak sebelumnya", 0, 60, 0)
        row["poutcome"] = c2.selectbox("Hasil kampanye sebelumnya", sorted(df["poutcome"].unique()))
        if "duration" in feats:
            row["duration"] = c3.number_input("Durasi telepon (detik)", 0, 5000, 200)
        go = st.form_submit_button("Prediksi")
    if go:
        x = pd.get_dummies(pd.DataFrame([row])).reindex(columns=res["columns"], fill_value=0)
        p = res["model"].predict_proba(x)[0, 1]
        st.markdown(kpi("PELUANG BERLANGGANAN", f"{p * 100:.1f}%"), unsafe_allow_html=True)
        st.success("Diprediksi BERLANGGANAN") if p >= .5 else st.info("Diprediksi TIDAK berlangganan")


def kesimpulan():
    st.title("Kesimpulan & Saran")
    st.markdown("""
**Kesimpulan**
- Dataset tidak seimbang (mayoritas `no`), sehingga akurasi saja tidak cukup; perhatikan F1 dan ROC AUC.
- Riwayat kontak (`poutcome`, `previous`), saldo, dan usia termasuk faktor yang berpengaruh.

**Saran**
- Coba model lain (Gradient Boosting, XGBoost) dan tuning hyperparameter.
- Gunakan teknik penyeimbang data (SMOTE) atau atur threshold prediksi.
- Hindari memakai `duration` untuk prediksi nyata karena menyebabkan data leakage.
    """)


# ------------------------------------------------------------------
# NAVIGASI
# ------------------------------------------------------------------
pg = st.navigation({
    "Pengantar": [
        st.Page(beranda, title="Beranda", icon=":material/home:", default=True),
        st.Page(tentang, title="Tentang Dataset", icon=":material/database:"),
        st.Page(eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page(preprocessing, title="Preprocessing", icon=":material/tune:"),
        st.Page(modelling, title="Modelling & Evaluasi", icon=":material/model_training:"),
    ],
    "Penerapan": [
        st.Page(prediksi, title="Prediksi Satu Nasabah", icon=":material/person:"),
        st.Page(kesimpulan, title="Kesimpulan & Saran", icon=":material/check_circle:"),
    ],
})

with st.sidebar:
    st.divider()
    st.file_uploader("Unggah dataset (opsional)", type="csv", key="upload")
    st.caption(f"{JUDUL} - data Bank Marketing")
    st.markdown("**Anggota Kelompok**")
    for n, nim in ANGGOTA:
        st.caption(f"{n} · {nim}")

pg.run()
