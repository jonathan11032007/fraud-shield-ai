# 🛡️ FraudShield AI — Sistem Hybrid Machine Learning & Deep Learning Kelas Industri

> **Studi Kasus Nyata:** Real-Time Payment Fraud & Account Takeover Detection (mengadaptasi arsitektur nyata **Stripe Radar**, **PayPal Risk Engine**, dan **GoTo Financial / GoPay Shield**).
>
> Proyek ini dirancang khusus untuk **belajar dari nol hingga standar produksi perusahaan besar** — setiap baris kode dilengkapi dokumentasi Bahasa Indonesia yang mengubah konsep matematis rumit menjadi analogi sehari-hari yang mudah dipahami.

---

## 🧭 Mengapa Perusahaan Besar Memadukan Machine Learning + Deep Learning?

Di buku teks lama, orang sering mempertentangkan *"Machine Learning vs Deep Learning"*. Di perusahaan teknologi modern, **keduanya justru digabungkan (Hybrid Ensemble)** karena memiliki keahlian yang saling melengkapi:

| Komponen | Teknologi Terkini yang Dipakai | Analogi Sederhana | Keunggulan Utama di Produksi |
| :--- | :--- | :--- | :--- |
| **Machine Learning Tabular** | **LightGBM** (Microsoft) + **XGBoost** (*Gradient Boosted Decision Trees*) | **300 Detektif Berantai**: Detektif ke-2 khusus mempelajari kesalahan Detektif ke-1 pada tabel angka. | Sangat tajam membuat aturan batas angka (*threshold*) & punya fitur penjelasan alasan **TreeSHAP**. |
| **Deep Learning Modern** | **PyTorch Dual-Stream Transformer** (*FT-Transformer* + *Behavioral Sequence Self-Attention* + *Focal Loss*) | **Pakar Psikologi Perilaku**: Membaca *urutan cerita* 5 transaksi terakhir user & menghubungkan sinyal halus antar kolom. | Mampu menangkap serangan beruntun seperti **Account Takeover** (*tes transaksi kecil Rp15rb → 2 menit kemudian kuras Rp8,5 juta ke kripto*). |
| **Hybrid Meta-Learner** | **Calibrated Logistic Stacking** + **Cost-Sensitive Rupiah Optimization** | **Hakim Ketua & Direktur Keuangan**: Menggabungkan suara ML + DL menjadi peluang nyata (0–100%) dan meminimalkan kerugian Rupiah. | Menghasilkan keputusan 3 tingkat (`APPROVE`, `STEP_UP_OTP`, `BLOCK`) dalam **< 15 milidetik** via **FastAPI**. |

---

## 🏗️ Diagram Arsitektur Alur Data (End-to-End)

```mermaid
flowchart LR
    A["📱 Transaksi Masuk\n(QRIS / E-Wallet / CC)"] --> B["⚙️ Point-in-Time\nFeature Engineering\n(Anti Data-Leakage)"]
    B --> C["🌲 Machine Learning\nLightGBM + XGBoost\n+ TreeSHAP Reasons"]
    B --> D["🧠 Deep Learning PyTorch\nFT-Transformer Tabular\n+ 5-Step Sequence Attention"]
    C --> E["⚖️ Hybrid Stacking\nMeta-Learner &\nKalibrasi Probabilitas"]
    D --> E
    E --> F{"🎯 Kebijakan Risiko\nOptimal Rupiah"}
    F -->|Risiko Rendah| G["✅ APPROVE\n(Transaksi Mulus)"]
    F -->|Risiko Menengah| H["🔐 STEP_UP_OTP\n(Minta PIN / Biometrik)"]
    F -->|Risiko Tinggi| I["🛑 BLOCK\n(Tolak & Lindungi Saldo)"]
```

---

## 📚 Urutan Membaca Kode Agar Cepat Paham (Kurikulum Belajar Mandiri)

Ikuti urutan file berikut dari atas ke bawah seperti membaca bab buku:

1. **`src/config.py` — Bab 1: Pusat Pengaturan & Makna Tiap Fitur**
   Pelajari 12 sinyal deteksi penipuan dunia nyata (seperti *velocity 1 jam*, *rasio nominal vs kebiasaan user*, *skor risiko IP*, dan *jeda menit antar transaksi*) serta mengapa parameter tidak boleh ditulis sembarangan di tengah kode.
2. **`src/data_pipeline.py` — Bab 2: Cara Mencegah Kesalahan #1 Pemula (*Data Leakage*)**
   Pelajari bagaimana perusahaan menghitung statistik historis user secara kronologis (*Point-in-Time*) dan membagi data berdasarkan **urutan waktu (*Time-Based Split*)**, bukan diacak sembarangan.
3. **`src/ml_gbdt.py` — Bab 3: Machine Learning Tabular & Explainable AI (`TreeSHAP`)**
   Pelajari cara kerja duet **LightGBM + XGBoost**, cara menangani data timpang (`scale_pos_weight`), *Early Stopping*, dan cara membedah alasan penolakan transaksi agar patuh regulasi OJK / Bank Indonesia.
4. **`src/dl_transformer.py` — Bab 4: Deep Learning PyTorch Modern (`FT-Transformer` + `Sequence Attention`)**
   Pelajari bagaimana teknologi inti di balik ChatGPT (**Multi-Head Self-Attention**) diadaptasi untuk data tabel & urutan perilaku transaksi, lengkap dengan **Binary Focal Loss**, **AdamW**, dan **Cosine Annealing LR**.
5. **`src/ensemble.py` — Bab 5: Menggabungkan ML + DL & Menghitung Untung-Rugi Rupiah**
   Pelajari teknik *Stacking Meta-Learner* di ruang *log-odds* serta cara mencari ambang batas keputusan (*threshold*) yang memaksimalkan **Rupiah yang diselamatkan**.
6. **`src/api_server.py` — Bab 6: Membawa Model AI ke Dunia Nyata dengan `FastAPI`**
   Pelajari cara membungkus seluruh sistem menjadi layanan *microservice* berkecepatan tinggi dengan validasi ketat `Pydantic v2`.

---

## 🚀 Cara Menjalankan Proyek

### 1. Instalasi Pustaka
```bash
pip install -r requirements.txt
```

### 2. Jalankan Pelatihan Lengkap (ML + DL + Hybrid Evaluasi)
```bash
PYTHONPATH=. python3 train_pipeline.py
```

### 3. Jalankan Pengujian Otomatis & Simulasi Serangan Real-Time
```bash
PYTHONPATH=. python3 tests/test_system.py
```

### 4. Nyalakan Server Produksi FastAPI (Opsional — Buka Dokumentasi Swagger UI di `/docs`)
```bash
PYTHONPATH=. uvicorn src.api_server:app --host 0.0.0.0 --port 8000
```

Contoh memanggil API menggunakan `curl`:
```bash
curl -X POST "http://localhost:8000/score-transaction" \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TX-DEMO-01",
    "user_id": "USR-77",
    "amount_idr": 7500000,
    "user_historical_avg_idr": 125000,
    "merchant_category": "crypto_exchange",
    "payment_method": "ewallet_balance",
    "device_type": "emulator",
    "tx_velocity_1h": 4,
    "distance_from_home_km": 480.0,
    "is_new_device": 1,
    "is_night_tx": 1,
    "ip_risk_score": 0.91,
    "time_since_prev_tx_min": 1.2,
    "failed_pin_attempts": 2,
    "recent_history": [
      {
        "amount_idr": 12000,
        "amount_vs_user_avg": 0.1,
        "distance_from_home_km": 479.0,
        "is_new_device": 1,
        "ip_risk_score": 0.88,
        "time_since_prev_tx_min": 30.0
      }
    ]
  }'
```

---

## 📖 Kamus Istilah Sulit -> Bahasa Sederhana

- **Data Leakage (Kebocoran Data):** Kesalahan fatal saat model tanpa sengaja "mengintip jawaban masa depan" waktu latihan (misal menghitung rata-rata belanja bulan Januari memakai data tanggal 1–31 Januari untuk menilai transaksi tanggal 2 Januari).
- **PR-AUC (*Precision-Recall AUC*):** Rapor terbaik untuk kasus langka seperti penipuan. Mengukur seberapa jitu AI menangkap penipu tanpa banyak salah tuduh orang jujur.
- **Embedding:** Mengubah kategori teks (seperti `"crypto_exchange"`) menjadi deretan 32 angka koordinat makna, sehingga AI paham bahwa `"crypto_exchange"` punya profil risiko lebih dekat ke `"gift_card"` daripada `"groceries"`.
- **Self-Attention:** Kemampuan jaringan saraf Transformer untuk menimbang hubungan antar petunjuk (misal: *"nominal besar"* saja mungkin wajar kalau beli tiket pesawat, tapi *"nominal besar + HP emulator baru + jam 2 pagi + 2 menit setelah tes Rp12.000"* adalah bahaya besar!).
- **Focal Loss:** Rumus pengajaran Deep Learning yang menyuruh AI berhenti membuang energi pada ribuan transaksi aman yang sudah gampang, dan fokus belajar dari kasus penipuan samar yang sulit.
- **TreeSHAP:** Teknik matematika (berbasis Teori Permainan / *Game Theory* pemenang Hadiah Nobel Lloyd Shapley) untuk menghitung secara adil berapa poin kontribusi masing-masing fitur terhadap keputusan akhir AI.
