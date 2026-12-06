# -*- coding: utf-8 -*-
"""
app.py
Aplikasi Dashboard Analitik, Perbandingan Model, dan Evaluasi Sentimen Ulasan
Berbasis Streamlit — Diselaraskan dengan alur google_colab_v_5.py.

Jalankan dengan:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pipeline import (
    NEG_WORDS,
    NET_WORDS,
    OTH_WORDS,
    PASTEL_CHART_COLORS,
    POS_WORDS,
    SENTIMENT_COLORS,
    SENTIMENT_LABELS,
    discover_saved_models,
    eda_augment,
    generate_sample_reviews_df,
    get_reference_dl_and_bert_results,
    lexicon_leakage_words,
    predict_new_review,
    read_csv_with_fallback,
    run_preprocessing_pipeline,
    train_experiment_1_decision_trees,
)

# ==================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ==================================================================
st.set_page_config(
    page_title="Dashboard Evaluasi Sentimen Ulasan",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Pilihan tema sederhana dan nyaman dibaca
THEMES = {
    "Putih Bersih (Terang)": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "sidebar_bg": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "#E2E8F0",
        "accent": "#1D4ED8",
        "plotly_template": "plotly_white",
        "bar_before": "#94A3B8",
        "bar_after": "#1D4ED8",
        "cm_scale": "Blues",
    },
    "Hangat Minimalis (Krem)": {
        "bg": "#F7F5F0",
        "surface": "#FFFFFF",
        "sidebar_bg": "#FDFCF9",
        "text": "#1C1917",
        "muted": "#57534E",
        "border": "#E7E5E4",
        "accent": "#0F766E",
        "plotly_template": "plotly_white",
        "bar_before": "#A8A29E",
        "bar_after": "#0F766E",
        "cm_scale": "Teal",
    },
    "Biru Tenang (Soft)": {
        "bg": "#EFF6FF",
        "surface": "#FFFFFF",
        "sidebar_bg": "#F8FAFC",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "#DBEAFE",
        "accent": "#0369A1",
        "plotly_template": "plotly_white",
        "bar_before": "#94A3B8",
        "bar_after": "#0369A1",
        "cm_scale": "Blues",
    },
    "Gelap Nyaman (Dark)": {
        "bg": "#0F172A",
        "surface": "#1E293B",
        "sidebar_bg": "#111827",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "border": "#334155",
        "accent": "#38BDF8",
        "plotly_template": "plotly_dark",
        "bar_before": "#64748B",
        "bar_after": "#38BDF8",
        "cm_scale": "Blues",
    },
}


def apply_theme_css(theme: dict) -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {theme["bg"]};
            color: {theme["text"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {theme["sidebar_bg"]};
            border-right: 1px solid {theme["border"]};
        }}
        section[data-testid="stSidebar"] * {{
            color: {theme["text"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }}
        [data-testid="stMetric"] {{
            background-color: {theme["surface"]};
            border: 1px solid {theme["border"]};
            border-radius: 10px;
            padding: 14px 16px;
        }}
        [data-testid="stMetricValue"] {{
            font-variant-numeric: tabular-nums;
            color: {theme["text"]};
        }}
        [data-testid="stMetricLabel"] {{
            color: {theme["muted"]};
        }}
        .stDataFrame {{
            font-variant-numeric: tabular-nums;
        }}
        h1, h2, h3, h4 {{
            color: {theme["text"]};
        }}
        .simple-card {{
            background-color: {theme["surface"]};
            border: 1px solid {theme["border"]};
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 12px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==================================================================
# CACHE PEMROSESAN & PELATIHAN
# ==================================================================
@st.cache_data(show_spinner=False)
def cached_sample_df(n_rows: int = 480) -> pd.DataFrame:
    return generate_sample_reviews_df(n_rows=n_rows, seed=42)


@st.cache_data(show_spinner=False)
def cached_preprocessing(raw_df: pd.DataFrame, review_col: str) -> dict:
    return run_preprocessing_pipeline(raw_df, review_col=review_col)


@st.cache_resource(show_spinner=False)
def cached_experiment_1(df_clean_hash: int, _prep: dict) -> dict:
    _ = df_clean_hash
    return train_experiment_1_decision_trees(_prep)


@st.cache_data(show_spinner=False)
def cached_reference_results() -> dict:
    return get_reference_dl_and_bert_results()


# ==================================================================
# SIDEBAR: PILIHAN TEMA & DATA ULASAN
# ==================================================================
with st.sidebar:
    st.title("Pengaturan Tampilan")
    selected_theme_name = st.selectbox(
        "Pilih Tema Dashboard",
        options=list(THEMES.keys()),
        index=0,
        help="Ubah warna latar dan gaya tampilan agar nyaman dibaca.",
    )
    active_theme = THEMES[selected_theme_name]
    apply_theme_css(active_theme)

    st.divider()
    st.subheader("Sumber Data Ulasan")

    uploaded_file = st.file_uploader(
        "Unggah File CSV (Opsional)",
        type=["csv"],
        help="Jika belum punya file CSV, dashboard otomatis memakai data contoh bawaan.",
    )

    raw_df: pd.DataFrame
    dataset_source_label: str

    if uploaded_file is not None:
        parsed_df, enc = read_csv_with_fallback(uploaded_file.getvalue())
        if parsed_df is not None:
            raw_df = parsed_df
            dataset_source_label = f"File CSV: {uploaded_file.name} ({enc})"
        else:
            st.error("File CSV tidak dapat dibaca. Menggunakan data contoh bawaan.")
            raw_df = cached_sample_df()
            dataset_source_label = "Data Contoh Bawaan"
    else:
        sample_size = st.select_slider(
            "Jumlah Data Contoh",
            options=[240, 480, 720, 960],
            value=480,
        )
        raw_df = generate_sample_reviews_df(n_rows=sample_size, seed=42)
        dataset_source_label = f"Data Contoh Bawaan ({sample_size} ulasan)"

    available_cols = raw_df.columns.tolist()
    default_col_idx = available_cols.index("Ulasan") if "Ulasan" in available_cols else 0
    selected_review_col = st.selectbox(
        "Kolom Teks Ulasan",
        options=available_cols,
        index=default_col_idx,
    )

    with st.expander("Status File Model (./models)"):
        saved_models_info = discover_saved_models("models")
        if saved_models_info["dir_exists"] and (
            saved_models_info["dt_models"]
            or saved_models_info["lstm_models"]
            or saved_models_info["indobert_dirs"]
        ):
            st.success("Model tersimpan terdeteksi dan siap digunakan.")
        else:
            st.caption(
                "Belum ada bobot tersimpan di `./models`. Decision Tree dilatih langsung; "
                "LSTM & IndoBERT memakai hasil referensi aman."
            )


# ==================================================================
# HEADER UTAMA SEDERHANA
# ==================================================================
st.title("Dashboard Evaluasi Sentimen Ulasan")
st.caption(f"{dataset_source_label} · Tema: {selected_theme_name} · 4 Kelas Sentimen")


# ==================================================================
# PROSES DATA & MODEL
# ==================================================================
try:
    with st.spinner("Menyiapkan data dan metrik evaluasi..."):
        prep = cached_preprocessing(raw_df, selected_review_col)
        df_raw = prep["df_raw"]
        df_clean = prep["df_clean"]
        X_train = prep["X_train"]
        X_test = prep["X_test"]
        y_train = prep["y_train"]
        y_test = prep["y_test"]
        X_train_balanced = prep["X_train_balanced"]
        y_train_balanced = prep["y_train_balanced"]

        df_hash = hash((len(df_clean), selected_review_col, str(df_clean["Ulasan_Clean"].iloc[:5].tolist())))
        exp1_out = cached_experiment_1(df_hash, prep)
        ref_out = cached_reference_results()
except Exception as exc:
    st.error("Terjadi kendala saat memproses dataset atau melatih model.")
    st.exception(exc)
    st.stop()

all_scenarios = {}
all_scenarios.update(exp1_out["scenarios"])
all_scenarios.update(ref_out["scenarios"])

tab_ringkasan, tab_model, tab_matriks, tab_ulasan, tab_uji = st.tabs(
    [
        "Ringkasan Data",
        "Perbandingan Model",
        "Matriks & Kurva Latih",
        "Daftar Ulasan",
        "Uji Teks Baru",
    ]
)


# ==================================================================
# TAB 1: RINGKASAN DATA & DISTRIBUSI KELAS
# ==================================================================
with tab_ringkasan:
    st.subheader("Ringkasan Jumlah Data & Sebaran Sentimen")
    st.write(
        "Ulasan dibersihkan otomatis dari angka, tanda baca, URL, serta kata kunci penentu agar model tidak sekadar menghafal."
    )

    n_awal = len(df_raw)
    n_bersih = len(df_clean)
    n_train = len(X_train)
    n_test = len(X_test)
    n_balanced = len(X_train_balanced)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Ulasan Awal", f"{n_awal:,}")
    c2.metric("Ulasan Siap Pakai", f"{n_bersih:,}", delta=f"{n_awal - n_bersih} ulasan pendek dibuang")
    c3.metric("Data Latih / Uji (80:20)", f"{n_train:,} / {n_test:,}")
    c4.metric("Data Latih Setelah EDA", f"{n_balanced:,}", delta=f"+{n_balanced - n_train:,} data penyeimbang")

    st.write("")
    col_pie, col_eda = st.columns(2, gap="large")

    with col_pie:
        st.markdown("#### Proporsi Sentimen Ulasan")
        class_counts = df_clean["Sentimen"].value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
        dist_df = pd.DataFrame({"Sentimen": class_counts.index, "Jumlah": class_counts.values})
        fig_pie = px.pie(
            dist_df,
            names="Sentimen",
            values="Jumlah",
            color="Sentimen",
            color_discrete_map=PASTEL_CHART_COLORS,
            hole=0.45,
            template=active_theme["plotly_template"],
        )
        fig_pie.update_traces(textposition="inside", textinfo="label+percent")
        fig_pie.update_layout(
            margin=dict(t=16, b=16, l=16, r=16),
            paper_bgcolor="rgba(0,0,0,0)",
            height=340,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_eda:
        st.markdown("#### Penyeimbangan Data Latih (Sebelum vs Sesudah EDA)")
        before_counts = y_train.value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
        after_counts = y_train_balanced.value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
        eda_comp_df = pd.DataFrame(
            {
                "Sentimen": SENTIMENT_LABELS * 2,
                "Jumlah": list(before_counts.values) + list(after_counts.values),
                "Kondisi": ["Sebelum EDA"] * 4 + ["Sesudah EDA"] * 4,
            }
        )
        fig_eda = px.bar(
            eda_comp_df,
            x="Sentimen",
            y="Jumlah",
            color="Kondisi",
            barmode="group",
            text_auto=True,
            color_discrete_map={
                "Sebelum EDA": active_theme["bar_before"],
                "Sesudah EDA": active_theme["bar_after"],
            },
            template=active_theme["plotly_template"],
        )
        fig_eda.update_layout(
            margin=dict(t=16, b=16, l=16, r=16),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Kelas Sentimen",
            yaxis_title="Jumlah Data Latih",
            height=340,
        )
        st.plotly_chart(fig_eda, use_container_width=True)

    with st.expander("Lihat Penjelasan Kata Kunci & Contoh Augmentasi EDA"):
        st.write("**Kata Positif:**", ", ".join(POS_WORDS))
        st.write("**Kata Negatif:**", ", ".join(NEG_WORDS))
        st.write("**Kata Netral:**", ", ".join(NET_WORDS))
        st.write("**Kata Others (Pengiriman/Toko):**", ", ".join(OTH_WORDS))
        st.caption(f"Seluruh {len(lexicon_leakage_words)} kata kunci di atas dihapus pada `clean_text()` untuk mencegah data leakage.")
        sample_row = df_clean[df_clean["Ulasan_Clean"].str.split().str.len() >= 3].head(2)
        if not sample_row.empty:
            demo_rows = [
                {
                    "Kelas": r["Sentimen"],
                    "Teks Bersih": r["Ulasan_Clean"],
                    "Hasil EDA": eda_augment(r["Ulasan_Clean"], insertion_limit=1, deletion_prob=0.15),
                }
                for _, r in sample_row.iterrows()
            ]
            st.dataframe(pd.DataFrame(demo_rows), use_container_width=True, hide_index=True)


# ==================================================================
# TAB 2: PERBANDINGAN ANTAR MODEL & SKENARIO
# ==================================================================
with tab_model:
    st.subheader("Perbandingan Performa Model")
    st.write("Bandingkan ketepatan model klasik (Decision Tree), Deep Learning (LSTM), dan IndoBERT sebelum serta sesudah penyeimbangan data EDA.")

    f1, f2 = st.columns([1.4, 1])
    with f1:
        exp_choice = st.selectbox(
            "Kelompok Eksperimen",
            options=[
                "Semua Eksperimen",
                "Eksperimen 1: Decision Tree",
                "Eksperimen 2: Bidirectional LSTM",
                "Eksperimen 2: LSTM Keras Tuner",
                "Eksperimen 3: IndoBERT",
                "Eksperimen 4: IndoBERT + LoRA",
            ],
        )
    with f2:
        aug_choice = st.radio(
            "Kondisi Data Latih",
            options=["Semua", "Non-Augmentasi", "Augmentasi (EDA)"],
            horizontal=True,
        )

    rows_comp = []
    for name, info in all_scenarios.items():
        if exp_choice != "Semua Eksperimen" and info["eksperimen"] != exp_choice:
            continue
        if aug_choice != "Semua" and info["skenario_aug"] != aug_choice:
            continue
        rows_comp.append(
            {
                "Nama Model": name,
                "Eksperimen": info["eksperimen"],
                "Data Latih": info["skenario_aug"],
                "Accuracy": info["accuracy"],
                "Precision": info["precision_macro"],
                "Recall": info["recall_macro"],
                "F1-Score": info["f1_macro"],
            }
        )

    comp_df = pd.DataFrame(rows_comp).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)

    if comp_df.empty:
        st.info("Tidak ada model yang sesuai dengan pilihan filter.")
    else:
        top_model = comp_df.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Model Paling Akurat", top_model["Nama Model"])
        m2.metric("Accuracy Tertinggi", f"{top_model['Accuracy'] * 100:.2f}%")
        m3.metric("F1-Score Tertinggi", f"{top_model['F1-Score'] * 100:.2f}%")

        fig_bar = px.bar(
            comp_df,
            x="F1-Score",
            y="Nama Model",
            color="Data Latih",
            orientation="h",
            text_auto=".1%",
            color_discrete_map={
                "Non-Augmentasi": active_theme["bar_before"],
                "Augmentasi (EDA)": active_theme["bar_after"],
            },
            template=active_theme["plotly_template"],
        )
        fig_bar.update_layout(
            xaxis=dict(range=[0, 1.08], tickformat=".0%"),
            yaxis=dict(categoryorder="total ascending"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=16, b=16, l=16, r=16),
            height=max(320, len(comp_df) * 34),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("#### Ringkasan Angka Semua Model")
        comp_display_df = comp_df.copy()
        for metric_col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
            comp_display_df[metric_col] = comp_display_df[metric_col].map(lambda v: f"{v * 100:.2f}%")
        st.dataframe(
            comp_display_df,
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Lihat Detail Teknis Keras Tuner, IndoBERT & LoRA (PEFT)"):
            hp_rows = [{"Skenario": k, **v} for k, v in ref_out["tuner_best_hps"].items()]
            st.markdown("**Hyperparameter Optimal LSTM (`keras_tuner`):**")
            st.dataframe(pd.DataFrame(hp_rows), use_container_width=True, hide_index=True)

            if "lora_config" in ref_out:
                st.markdown("**Konfigurasi PEFT LoRA pada IndoBERT:**")
                lora_rows = [{"Parameter": k, "Nilai": str(v)} for k, v in ref_out["lora_config"].items()]
                st.dataframe(pd.DataFrame(lora_rows), use_container_width=True, hide_index=True)

            bert_rows = [
                {"Skenario": sc, "Epoch": ep, "Train Loss": loss_val}
                for sc, h in ref_out["indobert_history"].items()
                for ep, loss_val in zip(h["epoch"], h["train_loss"])
            ]
            st.markdown("**Loss Pelatihan IndoBERT & LoRA (`indobenchmark/indobert-base-p2`):**")
            st.dataframe(pd.DataFrame(bert_rows), use_container_width=True, hide_index=True)


# ==================================================================
# TAB 3: CONFUSION MATRIX & KURVA PELATIHAN LSTM
# ==================================================================
with tab_matriks:
    st.subheader("Matriks Evaluasi & Kurva Belajar LSTM")

    selected_scenario = st.selectbox(
        "Pilih Model yang Ingin Dilihat",
        options=list(all_scenarios.keys()),
        index=0,
    )
    sc_data = all_scenarios[selected_scenario]

    cm_left, cm_right = st.columns([1.05, 1], gap="large")
    with cm_left:
        st.markdown("#### Confusion Matrix")
        st.caption("Angka pada diagonal utama menunjukkan jumlah tebakan model yang benar.")
        cm_df = pd.DataFrame(
            sc_data["confusion_matrix"],
            index=SENTIMENT_LABELS,
            columns=SENTIMENT_LABELS,
        )
        fig_cm = px.imshow(
            cm_df,
            labels=dict(x="Prediksi Model", y="Label Sebenarnya", color="Jumlah"),
            x=SENTIMENT_LABELS,
            y=SENTIMENT_LABELS,
            color_continuous_scale=active_theme["cm_scale"],
            text_auto="d",
            template=active_theme["plotly_template"],
        )
        fig_cm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=12, b=12, l=12, r=12),
            height=360,
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with cm_right:
        st.markdown("#### Ketepatan per Kelas Sentimen")
        rep_dict = sc_data["report_dict"]
        rep_rows = []
        for lbl in SENTIMENT_LABELS:
            r = rep_dict.get(lbl, {})
            rep_rows.append(
                {
                    "Kelas": lbl,
                    "Precision": f"{r.get('precision', 0.0) * 100:.2f}%",
                    "Recall": f"{r.get('recall', 0.0) * 100:.2f}%",
                    "F1-Score": f"{r.get('f1-score', 0.0) * 100:.2f}%",
                    "Jumlah Uji": f"{int(r.get('support', 0)):,}",
                }
            )
        st.dataframe(
            pd.DataFrame(rep_rows),
            use_container_width=True,
            hide_index=True,
        )
        st.metric("Akurasi Keseluruhan Model Ini", f"{sc_data['accuracy'] * 100:.2f}%")

    st.divider()
    st.markdown("#### Kurva Akurasi & Loss Pelatihan LSTM")
    lstm_choice = st.radio(
        "Pilih Skenario Pelatihan LSTM",
        options=list(ref_out["lstm_histories"].keys()),
        horizontal=True,
    )
    hist = ref_out["lstm_histories"][lstm_choice]

    acc_col, loss_col = st.columns(2, gap="large")
    with acc_col:
        fig_acc = go.Figure()
        fig_acc.add_trace(go.Scatter(x=hist["epoch"], y=hist["accuracy"], mode="lines+markers", name="Data Latih"))
        fig_acc.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_accuracy"], mode="lines+markers", name="Data Validasi"))
        fig_acc.update_layout(
            title="Perkembangan Akurasi per Epoch",
            xaxis_title="Epoch",
            yaxis_title="Akurasi",
            template=active_theme["plotly_template"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
        )
        st.plotly_chart(fig_acc, use_container_width=True)

    with loss_col:
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=hist["epoch"], y=hist["loss"], mode="lines+markers", name="Loss Latih"))
        fig_loss.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_loss"], mode="lines+markers", name="Loss Validasi"))
        fig_loss.update_layout(
            title="Penurunan Loss per Epoch",
            xaxis_title="Epoch",
            yaxis_title="Loss",
            template=active_theme["plotly_template"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
        )
        st.plotly_chart(fig_loss, use_container_width=True)


# ==================================================================
# TAB 4: DAFTAR & PENJELAJAH ULASAN
# ==================================================================
with tab_ulasan:
    st.subheader("Penjelajah Data Ulasan")

    ef1, ef2, ef3 = st.columns([1.4, 1.2, 1.2])
    with ef1:
        keyword_query = st.text_input("Cari Kata Kunci Ulasan", placeholder="Contoh: glowing, bocor, kurir...")
    with ef2:
        sentiment_filter = st.multiselect(
            "Filter Kelas Sentimen",
            options=SENTIMENT_LABELS,
            default=SENTIMENT_LABELS,
        )
    with ef3:
        selected_dt_eval = st.selectbox(
            "Bandingkan dengan Prediksi",
            options=list(exp1_out["scenarios"].keys()),
        )

    test_indices = X_test.index
    explorer_df = df_clean.loc[test_indices].copy()
    explorer_df["Prediksi_Model"] = exp1_out["scenarios"][selected_dt_eval]["y_pred"]

    if sentiment_filter:
        explorer_df = explorer_df[explorer_df["Sentimen"].isin(sentiment_filter)]
    else:
        explorer_df = explorer_df.iloc[0:0]

    if keyword_query.strip():
        q_low = keyword_query.strip().lower()
        explorer_df = explorer_df[
            explorer_df["Ulasan"].astype(str).str.lower().str.contains(q_low, na=False)
            | explorer_df["Ulasan_Clean"].astype(str).str.lower().str.contains(q_low, na=False)
        ]

    st.caption(f"Menampilkan {len(explorer_df):,} ulasan data uji.")
    display_cols = [c for c in ["ID", "Ulasan", "Ulasan_Clean", "Sentimen", "Prediksi_Model"] if c in explorer_df.columns]
    st.dataframe(explorer_df[display_cols], use_container_width=True, height=380, hide_index=True)

    st.download_button(
        label="Unduh Hasil Filter (CSV)",
        data=explorer_df[display_cols].to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_filter_sentimen_ulasan.csv",
        mime="text/csv",
        type="primary",
    )


# ==================================================================
# TAB 5: SIMULASI / UJI COBA PREDIKSI TEKS BARU
# ==================================================================
with tab_uji:
    st.subheader("Uji Coba Prediksi Kalimat Baru")
    st.write("Ketik satu ulasan produk di bawah ini untuk melihat hasil pembersihan teks dan prediksi sentimennya.")

    sample_presets = {
        "Contoh Positif": "Serumnya baguuus bgt!! Bikin kulit glowing, wanginya lembut, dan cepat meresap cek https://contoh.id 100%.",
        "Contoh Negatif": "Kecewaa parah baru 2 hari pakai langsung breakout, kulit merah gatal dan botolnya bocor pas datang!",
        "Contoh Netral": "Baru coba produk ini minggu ini, teksturnya standar lumayan lah semoga cocok di wajah.",
        "Contoh Pengiriman (Others)": "Admin toko fast respon tapi kurir ekspedisi salah antar paket dan packing dus agak penyok.",
    }

    if "input_ulasan_simulasi" not in st.session_state:
        st.session_state["input_ulasan_simulasi"] = sample_presets["Contoh Positif"]

    p_cols = st.columns(4)
    for col_btn, (btn_label, btn_text) in zip(p_cols, sample_presets.items()):
        if col_btn.button(btn_label, use_container_width=True):
            st.session_state["input_ulasan_simulasi"] = btn_text

    user_review = st.text_area("Tulis Ulasan di Sini", key="input_ulasan_simulasi", height=100)

    model_predict_options = list(exp1_out["scenarios"].keys()) + [
        "Skenario 2A: LSTM (Non-Augmentasi)",
        "Skenario 2B: LSTM (Augmentasi)",
        "Skenario 3A: IndoBERT (Non-Augmentasi)",
        "Skenario 3B: IndoBERT (Augmentasi)",
        "Skenario 4A: IndoBERT + LoRA (Non-Augmentasi)",
        "Skenario 4B: IndoBERT + LoRA (Augmentasi)",
    ]
    chosen_predict_model = st.selectbox("Pilih Model Prediksi", options=model_predict_options, index=0)

    if user_review.strip():
        pred_out = predict_new_review(
            raw_text=user_review,
            model_choice=chosen_predict_model,
            dt_artifacts=exp1_out["artifacts"],
            models_dir="models",
        )
        trace = pred_out["trace"]
        pred_label = pred_out["predicted_label"]
        pred_color = SENTIMENT_COLORS.get(pred_label, active_theme["accent"])

        left_col, right_col = st.columns(2, gap="large")
        with left_col:
            st.markdown(
                f"""
                <div class="simple-card">
                    <div style="font-size:13px; color:{active_theme['muted']};">Hasil Prediksi Sentimen</div>
                    <div style="font-size:30px; font-weight:700; color:{pred_color}; margin-top:4px;">{pred_label}</div>
                    <div style="font-size:12px; color:{active_theme['muted']}; margin-top:6px;">
                        Teks bersih (<code>Ulasan_Clean</code>): <strong>{trace['Ulasan_Clean'] or '(kosong)'}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right_col:
            prob_df = pd.DataFrame(
                {
                    "Kelas": SENTIMENT_LABELS,
                    "Keyakinan": [pred_out["probabilities"].get(lbl, 0.0) for lbl in SENTIMENT_LABELS],
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Keyakinan",
                y="Kelas",
                orientation="h",
                color="Kelas",
                color_discrete_map=SENTIMENT_COLORS,
                text_auto=".0%",
                template=active_theme["plotly_template"],
            )
            fig_prob.update_layout(
                xaxis=dict(range=[0, 1.08], tickformat=".0%"),
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=8, b=8, l=8, r=8),
                height=210,
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        with st.expander("Lihat Detail Tahapan Pembersihan Teks (`clean_text`)"):
            steps_df = pd.DataFrame(
                [
                    {"Tahap": "1. Teks Asli", "Hasil": trace["raw"]},
                    {"Tahap": "2. Hapus Karakter Berulang & Tanda Baca", "Hasil": trace["no_punctuation"]},
                    {
                        "Tahap": "3. Kata Anti-Leakage Dihapus",
                        "Hasil": ", ".join(trace["removed_leakage"]) if trace["removed_leakage"] else "(tidak ada)",
                    },
                    {"Tahap": "4. Hasil Akhir (Ulasan_Clean)", "Hasil": trace["Ulasan_Clean"] or "(kosong)"},
                ]
            )
            st.dataframe(steps_df, use_container_width=True, hide_index=True)
            st.caption(f"Sumber inferensi: {pred_out['mode']}")
