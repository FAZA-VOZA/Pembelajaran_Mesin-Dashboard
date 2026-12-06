# Dashboard Analitik & Evaluasi Sentimen Ulasan Produk

Aplikasi dashboard interaktif untuk menganalisis sentimen ulasan produk ke dalam 4 kelas (**Positif**, **Negatif**, **Netral**, dan **Others**) serta membandingkan performa berbagai skenario pemodelan—mulai dari **Decision Tree**, **Bidirectional LSTM (+ Keras Tuner)**, **IndoBERT**, hingga **IndoBERT + LoRA (PEFT)**—berdasarkan alur preprocessing dan eksperimen pada notebook/skrip `google_colab_v_5 (3).py`.

Proyek ini menyediakan dua cara penggunaan yang saling selaras:
1. **Dashboard Web Interaktif (React + Vite + Tailwind CSS)** — tampilan minimalis **Terang / Gelap** yang ringan dan siap langsung dijalankan di browser.
2. **Aplikasi Python Streamlit (`app.py` + `pipeline.py`)** — versi Python lokal yang dapat melatih Decision Tree secara langsung serta memuat bobot model tersimpan (`joblib`, `.keras`/`.h5`, checkpoint IndoBERT, maupun adapter LoRA PEFT) dari folder `./models/`.

---

## Alur Preprocessing & Eksperimen Model

Seluruh logika pengolahan teks dan pemetaan skenario pada dashboard mengikuti tahapan berikut:

1. **Pelabelan Otomatis 4 Kelas (`label_sentiment`)**
   - **`Positif`**: ulasan yang memuji kualitas/manfaat produk (mis. *bagus*, *cocok*, *lembut*, *glowing*, *mantap*, *original*, dsb.).
   - **`Negatif`**: keluhan efek atau kualitas produk (mis. *kecewa*, *breakout*, *jerawat*, *gatal*, *panas*, *bocor*, *palsu*, dsb.).
   - **`Netral`**: ulasan netral/awal pemakaian (mis. *lumayan*, *biasa*, *cukup*, *standar*, *semoga*, *baru coba*, dsb.).
   - **`Others`**: ulasan terkait pengiriman, kurir, pengemasan, atau layanan penjual (mis. *kurir*, *ekspedisi*, *pengiriman*, *packing*, *seller*, *admin*, *retur*, dsb.).
2. **Pembersihan Teks Anti-Leakage (`clean_text`)**
   - Mengubah huruf menjadi kecil (*lowercase*), menormalkan huruf berulang (`baguuus` -> `bagus`), menghapus URL, angka, dan tanda baca.
   - Menghapus *stopwords* Bahasa Indonesia serta seluruh kata kunci penentu label (`lexicon_leakage_words`) agar model benar-benar belajar dari konteks kalimat, bukan sekadar menghafal kata kunci lexicon.
   - Menyaring ulasan yang memiliki kurang dari 2 kata setelah dibersihkan, lalu melakukan **Stratified Train-Test Split (80:20)**.
3. **Penyeimbangan Data Latih dengan EDA (`balance_training_data_eda`)**
   - Menggunakan *Easy Data Augmentation* (*semantic insertion* dan *random deletion*) pada data latih (`Train`) untuk menyamakan jumlah sampel kelas minoritas hingga setara dengan kelas terbanyak.
4. **Empat Kelompok Eksperimen Pemodelan**
   - **Eksperimen 1 — Decision Tree**: membandingkan *Bag of Words (BoW)*, *TF-IDF*, *N-Gram (1-3)*, dan *N-Gram (2-3)* pada kondisi **Non-Augmentasi** vs **Augmentasi (EDA)**.
   - **Eksperimen 2 — Bidirectional LSTM & Keras Tuner**: dilatih pada subset *stratified* 10.000 data latih (Skenario 2A Non-Augmentasi dengan `class_weight='balanced'` vs Skenario 2B Augmentasi EDA) lengkap dengan hasil pencarian hyperparameter `keras_tuner` dan kurva *accuracy/loss* per epoch.
   - **Eksperimen 3 — IndoBERT Full Fine-Tuning (`indobenchmark/indobert-base-p2`)**: evaluasi pada **Skenario 3A (Non-Augmentasi)** dan **Skenario 3B (Augmentasi)** dengan `max_len=64` dan AdamW (`lr=2e-5`).
   - **Eksperimen 4 — IndoBERT + LoRA (`peft`)**: *Parameter-Efficient Fine-Tuning* pada **Skenario 4A (Non-Augmentasi)** dan **Skenario 4B (Augmentasi EDA)** (masing-masing 10.000 subset *stratified*) dengan `TaskType.SEQ_CLS`, `r=8`, `lora_alpha=16`, `lora_dropout=0.1`, `target_modules=["query", "value"]`, AdamW (`lr=1e-4`), dan ~0,24% parameter terlatih dari total ~124,7 juta parameter IndoBERT.

---

## Panduan Penggunaan Dashboard

### Kontrol Utama (Bilah Atas)
- **Tombol Tema (`Gelap` / `Terang`)**: mengganti tampilan antara mode **Terang** dan mode **Gelap**.
- **Tombol `Unggah CSV`**: mengunggah dataset ulasan milik Anda sendiri untuk langsung dianalisis di dashboard.
  - Mendukung file CSV dengan pemisah koma (`,`) maupun titik koma (`;`).
  - Mendukung sel teks multi-baris bertanda kutip (standar RFC-4180) serta *encoding* `UTF-8` maupun `Windows-1252`.
  - Otomatis mendeteksi kolom bernama `ulasan`, `review`, `komentar`, `text`, atau `comment` (atau kolom pertama jika nama berbeda).
  - **Tanpa batas jumlah baris** — seluruh ulasan pada file CSV akan diproses dan ditampilkan dengan paginasi tabel.
  - Gunakan tombol **Kembali ke Data Contoh** untuk mengembalikan dataset bawaan kapan saja.

### Lima Tab Utama
1. **Ringkasan**
   - Menampilkan KPI utama: Total Ulasan Awal, Ulasan Valid (setelah penyaringan `< 2` kata), proporsi Latih / Uji (`80:20`), dan total data latih sesudah penyeimbangan EDA.
   - Grafik donat proporsi 4 kelas sentimen dan grafik perbandingan jumlah sampel latih **Sebelum vs Sesudah EDA**.
2. **Perbandingan**
   - Memfilter hasil metrik (**Accuracy**, **Precision**, **Recall**, dan **F1-Score Macro**) berdasarkan kelompok eksperimen (termasuk **IndoBERT + LoRA (PEFT)**) dan kondisi data (**Semua**, **Non-Augmentasi**, **Augmentasi (EDA)**).
   - Dilengkapi panel rincian **Efisiensi IndoBERT + LoRA (PEFT)** yang menampilkan konfigurasi `LoraConfig` (`r`, `lora_alpha`, `lora_dropout`, `target_modules`, *trainable parameters*) dan perbandingan *training loss* Epoch 1–3 untuk Skenario 4A & 4B terhadap IndoBERT 3A/3B.
3. **Evaluasi**
   - Memilih model/skenario tertentu untuk melihat **Confusion Matrix** 4×4, tabel ketepatan (*Precision*, *Recall*, *F1-Score*) per kelas sentimen, serta kurva belajar **Akurasi** dan **Loss per Epoch** untuk model LSTM (Skenario 2A & 2B).
4. **Ulasan**
   - Menjelajah daftar ulasan asli beserta hasil `Ulasan_Clean`, label sentimen, dan prediksi model.
   - Mendukung pencarian kata kunci, filter multi-kelas sentimen, pemilihan model pembanding, paginasi 50 baris per halaman, dan tombol **Unduh CSV** untuk menyimpan hasil filter.
5. **Uji Kalimat**
   - Memasukkan kalimat ulasan baru (atau mencoba tombol contoh preset Positif, Negatif, Netral, dan Pengiriman) untuk melihat hasil prediksi sentimen, skor keyakinan per kelas, serta rincian langkah pembersihan teks `clean_text()` (termasuk daftar kata anti-leakage yang dihapus).

---

## Cara Menjalankan Aplikasi

### Opsi 1: Menjalankan Dashboard Web (React + Vite)

**Prasyarat:** Node.js versi 18 ke atas.

1. Pasang seluruh dependensi proyek:
   ```bash
   npm install
   ```
2. Jalankan server pengembangan (berjalan pada port `3000`):
   ```bash
   npm run dev
   ```
3. Buka browser dan akses:
   ```text
   http://localhost:3000
   ```
4. Untuk membuat build produksi dan memeriksa tipe TypeScript:
   ```bash
   npm run lint
   npm run build
   ```

---

### Opsi 2: Menjalankan Dashboard Python Streamlit (`app.py`)

**Prasyarat:** Python 3.10 atau lebih baru.

1. *(Opsional namun disarankan)* Buat dan aktifkan virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   .venv\Scripts\activate           # Windows
   ```
2. Pasang dependensi inti Python:
   ```bash
   pip install -r requirements.txt
   ```
   > **Catatan:** Jika Anda ingin memuat bobot model Deep Learning / IndoBERT / LoRA hasil pelatihan Colab secara langsung pada tab **Uji Kalimat**, pasang juga paket opsional di bagian bawah `requirements.txt`:
   > ```bash
   > pip install tensorflow keras-tuner torch transformers peft
   > ```
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
4. *(Opsional)* Meletakkan hasil model tersimpan dari Google Colab ke folder `./models/`:
   - `models/dt_model.joblib` dan `models/dt_vectorizer.joblib` untuk Decision Tree tersimpan.
   - File `.keras` / `.h5` beserta `tokenizer*.json`/`.pkl` (dan opsional `label_encoder*.pkl`) untuk model Bidirectional LSTM.
   - Direktori model IndoBERT hasil `save_pretrained()` (berisi `config.json`) untuk IndoBERT Full.
   - Direktori adapter LoRA PEFT hasil `save_pretrained()` (berisi `adapter_config.json`) untuk **IndoBERT + LoRA**.
   - File `models/experiment_results.json` apabila ingin menimpa metrik referensi bawaan dengan metrik hasil run Colab terbaru.
   - Jika folder `./models/` belum tersedia, aplikasi tetap berjalan normal menggunakan pelatihan Decision Tree langsung (*live*) serta fallback aman untuk model lainnya.

---

## Struktur Proyek

```text
.
├── app.py                     # Antarmuka dashboard Python Streamlit (5 tab)
├── pipeline.py                # Preprocessing, pelabelan, EDA, pelatihan DT, evaluasi & inferensi LoRA/IndoBERT
├── requirements.txt           # Daftar dependensi Python
├── index.html                 # Entry HTML dashboard web
├── package.json               # Konfigurasi & skrip aplikasi web React/Vite
└── src/
    ├── App.tsx                # Antarmuka dashboard web (tema Terang/Gelap, 5 tab, unggah/unduh CSV)
    ├── index.css              # Konfigurasi Tailwind CSS
    ├── main.tsx               # Entry point React
    └── data/
        └── sentimentPipeline.ts  # Implementasi preprocessing, pelabelan, EDA & metrik eksperimen 1–4
```
