# 🛡️ FraudShield AI — Kurikulum Interaktif Jupyter Notebook (`.ipynb`) Machine Learning & Deep Learning Kelas Industri

> **Studi Kasus Nyata:** Real-Time Payment Fraud & Account Takeover Detection (mengadaptasi arsitektur nyata **Stripe Radar**, **PayPal Risk Engine**, dan **GoTo Financial / GoPay Shield**).
>
> **100% Berbasis Interactive Jupyter Notebook (`.ipynb`) yang Sudah Dijalankan (*Pre-Executed*)!**
> Setiap potongan kode (*cell*) sudah dieksekusi langkah demi langkah lengkap dengan **tabel hasil, log pelatihan, penjelasan Bahasa Indonesia, dan grafik visualisasi** langsung di bawah kode — sehingga Anda bisa mempelajarinya dengan sangat mudah langsung di GitHub, VS Code, JupyterLab, maupun Google Colab.

---

## 🧭 Mengapa Perusahaan Besar Memadukan Machine Learning + Deep Learning?

Di perusahaan teknologi modern, **Machine Learning Tabular** dan **Deep Learning** digabungkan (**Hybrid Stacking Ensemble**) karena saling melengkapi:

| Komponen | Teknologi Terkini yang Dipakai | Analogi Sederhana | Keunggulan Utama di Produksi |
| :--- | :--- | :--- | :--- |
| **Machine Learning Tabular** | **LightGBM** (Microsoft) + **XGBoost** (*Gradient Boosted Decision Trees*) | **300 Detektif Berantai**: Detektif ke-2 khusus mempelajari kesalahan Detektif ke-1 pada tabel angka. | Sangat tajam membuat aturan batas angka (*threshold*) & punya fitur penjelasan alasan **TreeSHAP**. |
| **Deep Learning Modern** | **PyTorch Dual-Stream Transformer** (*FT-Transformer* + *Behavioral Sequence Self-Attention* + *Focal Loss*) | **Pakar Psikologi Perilaku**: Membaca *urutan cerita* 5 transaksi terakhir user & menghubungkan sinyal halus antar kolom. | Mampu menangkap serangan beruntun seperti **Account Takeover** (*tes transaksi kecil Rp15rb → 2 menit kemudian kuras Rp8,5 juta ke kripto*). |
| **Hybrid Meta-Learner** | **Calibrated Logistic Stacking** + **Cost-Sensitive Rupiah Optimization** | **Hakim Ketua & Direktur Keuangan**: Menggabungkan suara ML + DL menjadi peluang nyata (0–100%) dan meminimalkan kerugian Rupiah. | Menghasilkan keputusan 3 tingkat (`APPROVE`, `STEP_UP_OTP`, `BLOCK`) dalam **< 15 milidetik** via **FastAPI**. |

---

## 🏗️ Diagram Arsitektur Alur Data (End-to-End)

```mermaid
flowchart LR
    A["📱 Transaksi Masuk\n(QRIS / E-Wallet / CC)"] --> B["⚙️ Notebook 01 & 02\nPoint-in-Time Features\n(Anti Data-Leakage)"]
    B --> C["🌲 Notebook 03: ML\nLightGBM + XGBoost\n+ Grafik TreeSHAP"]
    B --> D["🧠 Notebook 04: DL\nPyTorch FT-Transformer\n+ 5-Step Sequence Attention"]
    C --> E["⚖️ Notebook 05: Hybrid\nStacking Meta-Learner &\nKurva Optimasi Rupiah"]
    D --> E
    E --> F["🚀 Notebook 06: FastAPI\nReal-Time Microservice\nAPPROVE / OTP / BLOCK"]
```

---

## 📚 Daftar 6 Notebook Pembelajaran Step-by-Step (Klik untuk Membaca Hasilnya!)

Seluruh proyek dibagi menjadi **6 bab `.ipynb` berurutan** yang masing-masing sudah berisi *output* tabel dan grafik nyata:

1. 📘 **[`01_Konfigurasi_dan_Pemahaman_Fitur_FinTech.ipynb`](./01_Konfigurasi_dan_Pemahaman_Fitur_FinTech.ipynb)**
   - Memahami pusat konfigurasi sistem, tabel perbandingan 12 sinyal transaksi pelanggan jujur vs peretas, visualisasi efek logaritma nominal Rupiah (`np.log1p`), dan simulasi hitungan untung-rugi salah blokir.
2. 📘 **[`02_Simulasi_Data_dan_Feature_Engineering_Anti_Leakage.ipynb`](./02_Simulasi_Data_dan_Feature_Engineering_Anti_Leakage.ipynb)**
   - Membangun 12.000 transaksi realistis, mengintip kronologi nyata korban *Account Takeover*, menghitung fitur *Point-in-Time* bebas *Data Leakage*, melihat isi Tensor 3D `(12000, 5, 6)`, dan melakukan *Time-Based Split* (70% / 15% / 15%).
3. 📘 **[`03_Machine_Learning_LightGBM_dan_XGBoost_TreeSHAP.ipynb`](./03_Machine_Learning_LightGBM_dan_XGBoost_TreeSHAP.ipynb)**
   - Melatih **LightGBM** & **XGBoost** dengan `scale_pos_weight` + *Early Stopping*, membandingkan skor keduanya vs duet gabungan, menampilkan grafik **Global Feature Importance**, dan membongkar alasan penolakan 1 transaksi menggunakan **TreeSHAP**.
4. 📘 **[`04_Deep_Learning_PyTorch_FT_Transformer_dan_Sequence.ipynb`](./04_Deep_Learning_PyTorch_FT_Transformer_dan_Sequence.ipynb)**
   - Membuktikan tabel angka **Binary Focal Loss** vs *Cross-Entropy* biasa, melihat perubahan dimensi tensor di `NumericalFeatureTokenizer`, merakit **PyTorch `FraudBehavioralTransformer`**, memplot kurva belajar 18 Epoch, dan memvisualisasikan grafik **Sequence Self-Attention Weights**.
5. 📘 **[`05_Hybrid_Ensemble_Kalibrasi_dan_Optimasi_Rupiah.ipynb`](./05_Hybrid_Ensemble_Kalibrasi_dan_Optimasi_Rupiah.ipynb)**
   - Menggabungkan ML + DL di ruang *Log-Odds* dengan *Stacking Meta-Learner*, memplot kurva **Penghematan Rupiah Bersih vs Threshold**, menetapkan kebijakan 3-level (`APPROVE`, `STEP_UP_OTP`, `BLOCK`), dan memplot kurva *Precision-Recall* Head-to-Head di Test Set.
6. 📘 **[`06_Production_FastAPI_Microservice_dan_Live_Testing.ipynb`](./06_Production_FastAPI_Microservice_dan_Live_Testing.ipynb)**
   - Membungkus seluruh sistem menjadi layanan REST API **`FastAPI` + `Pydantic v2`** dan langsung mengujinya *live* pada 3 skenario nyata (Makan siang QRIS, Belanja gadget luar kota malam hari, dan Serangan *Account Takeover* kripto dalam waktu respons milidetik).

---

## 🚀 Cara Menjalankan Ulang di Laptop / Jupyter / VS Code

Jika Anda hanya ingin **membaca & belajar**, cukup klik masing-masing file `.ipynb` di atas langsung di GitHub — seluruh hasil dan grafiknya sudah tampil!

Jika Anda ingin **mengutak-atik angka dan menjalankan ulang (*Run All*)** sendiri:
```bash
git clone https://github.com/jonathan11032007/fraud-shield-ai.git
cd fraud-shield-ai
pip install -r requirements.txt
jupyter notebook
```
Jalankan secara berurutan dari `01_...ipynb` hingga `06_...ipynb`.

---

## 📖 Kamus Istilah Sulit -> Bahasa Sederhana

- **Data Leakage (Kebocoran Data):** Kesalahan fatal saat model tanpa sengaja "mengintip jawaban masa depan" waktu latihan.
- **PR-AUC (*Precision-Recall AUC*):** Rapor terbaik untuk kasus langka seperti penipuan — mengukur ketepatan menangkap penipu tanpa salah menuduh pelanggan jujur.
- **Embedding & Feature Tokenizer:** Mengubah kategori teks maupun kolom angka menjadi deretan 32 angka koordinat makna agar dapat diproses oleh *Self-Attention*.
- **Self-Attention:** Kemampuan jaringan saraf Transformer menimbang kaitan antar petunjuk dan urutan riwayat waktu.
- **Focal Loss:** Rumus pengajaran Deep Learning yang menyuruh AI fokus belajar dari kasus penipuan samar yang sulit ditebak.
- **TreeSHAP:** Teknik matematika berbasis *Game Theory* untuk menghitung secara adil berapa poin kontribusi tiap fitur terhadap keputusan blokir AI.
