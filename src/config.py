"""
================================================================================
MODUL 1: KONFIGURASI TERPUSAT (config.py)
================================================================================
Mengapa perusahaan besar selalu memisahkan konfigurasi ke satu file khusus?
1. Mencegah "Magic Numbers" (angka misterius yang tersebar di tengah kode).
2. Memudahkan eksperimen: Data Scientist cukup mengubah angka di sini tanpa
   menyentuh logika algoritma yang sensitif.
3. Konsistensi antara fase Training (pelatihan) dan Serving (API produksi).
================================================================================
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# Lokasi folder utama proyek dan folder penyimpanan model yang sudah dilatih
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


@dataclass
class FraudSystemConfig:
    """
    Cetak biru pengaturan seluruh sistem Machine Learning & Deep Learning.
    Menggunakan `@dataclass` (fitur Python modern) agar tipe data jelas dan rapi.
    """

    # -------------------------------------------------------------------------
    # 1. PENGATURAN DATA & SIMULASI TRANSAKSI
    # -------------------------------------------------------------------------
    random_seed: int = 42          # Kunci acak agar hasil eksperimen selalu konsisten (reproducible)
    n_users: int = 800             # Jumlah pengguna unik dalam ekosistem pembayaran
    n_transactions: int = 12_000   # Total transaksi historis untuk pelatihan & pengujian
    seq_len: int = 5               # Panjang riwayat transaksi terakhir yang dibaca Deep Learning

    # Pembagian data berdasarkan WAKTU (Time-Based Split), BUKAN acak!
    # Di dunia nyata, kita melatih model dari data masa lalu untuk memprediksi masa depan.
    train_ratio: float = 0.70      # 70% transaksi paling awal untuk melatih model
    val_ratio: float = 0.15        # 15% transaksi berikutnya untuk menyetel (tuning) & validasi
    # Sisa 15% transaksi paling baru otomatis menjadi Test Set (simulasi produksi nyata)

    # -------------------------------------------------------------------------
    # 2. DAFTAR FITUR (SINYAL DETEKSI)
    # -------------------------------------------------------------------------
    # Fitur kategori (teks/kode yang akan diubah menjadi angka / Embedding)
    categorical_cols: List[str] = field(default_factory=lambda: [
        "merchant_category",       # Kategori toko: groceries, food, electronics, crypto, gift_card, travel
        "payment_method",          # Metode bayar: qris, ewallet_balance, credit_card, virtual_account
        "device_type",             # Jenis perangkat: android, ios, web_desktop, emulator
    ])

    # Fitur numerik hasil rekayasa fitur (Feature Engineering ala FinTech)
    numerical_cols: List[str] = field(default_factory=lambda: [
        "amount_log",              # Logaritma nominal transaksi (meredam angka ekstrem jutaan rupiah)
        "amount_vs_user_avg",      # Rasio nominal saat ini dibanding rata-rata kebiasaan user tersebut
        "tx_velocity_1h",          # Berapa kali user bertransaksi dalam 1 jam terakhir (deteksi serangan bot)
        "distance_from_home_km",   # Jarak lokasi transaksi dari lokasi biasa user (km)
        "is_new_device",           # Apakah transaksi memakai HP/browser yang belum pernah dipakai user? (0/1)
        "is_night_tx",             # Apakah transaksi terjadi di jam rawan (00:00 - 04:59 pagi)? (0/1)
        "ip_risk_score",           # Skor reputasi IP / VPN / Proxy (0.0 aman s.d. 1.0 sangat mencurigakan)
        "time_since_prev_tx_min",  # Jeda menit sejak transaksi user sebelumnya (jeda < 1 menit patut dicurigai)
        "failed_pin_attempts",     # Jumlah salah masuk PIN sebelum transaksi ini berhasil
    ])

    # Fitur untuk tiap langkah dalam urutan riwayat (Sequence) di Deep Learning
    sequence_feature_cols: List[str] = field(default_factory=lambda: [
        "amount_log",
        "amount_vs_user_avg",
        "distance_from_home_km",
        "is_new_device",
        "ip_risk_score",
        "time_since_prev_tx_min",
    ])

    # -------------------------------------------------------------------------
    # 3. HYPERPARAMETER MACHINE LEARNING (LightGBM & XGBoost)
    # -------------------------------------------------------------------------
    gbdt_n_estimators: int = 300       # Jumlah maksimum pohon keputusan yang dibangun berurutan
    gbdt_learning_rate: float = 0.04   # Kecepatan belajar tiap pohon (kecil = lebih teliti & tidak mudah hafal)
    gbdt_max_depth: int = 5            # Kedalaman pohon (dibatasi agar model belajar pola umum, bukan menghafal)

    # -------------------------------------------------------------------------
    # 4. HYPERPARAMETER DEEP LEARNING (PyTorch FT-Transformer + Sequence)
    # -------------------------------------------------------------------------
    dl_embed_dim: int = 32             # Ukuran vektor representasi (embedding) tiap fitur di ruang Transformer
    dl_num_heads: int = 4              # Jumlah "kepala perhatian" (Multi-Head Self-Attention)
    dl_dropout: float = 0.15           # Persentase neuron yang dimatikan acak saat latihan (cegah overfitting)
    dl_batch_size: int = 128           # Jumlah transaksi yang diproses serentak dalam 1 langkah latihan
    dl_epochs: int = 18                # Berapa kali jaringan saraf membaca seluruh data latihan
    dl_learning_rate: float = 2e-3     # Kecepatan update bobot jaringan saraf (AdamW optimizer)

    # -------------------------------------------------------------------------
    # 5. KEBIJAKAN BISNIS & BIAYA RISIKO (Cost-Sensitive Decisioning)
    # -------------------------------------------------------------------------
    # Di perusahaan nyata, kita TIDAK asal memakai batas probabilitas 0.50!
    # Kita menghitung dampak finansial:
    false_positive_cost_idr: float = 85_000.0    # Biaya salah blokir user jujur (potensi churn + biaya CS)
    fraud_recovery_rate: float = 0.85            # Persentase kerugian transaksi fraud yang berhasil diselamatkan jika diblokir


# Instansiasi objek konfigurasi default yang siap diimpor oleh seluruh modul lain
DEFAULT_CONFIG = FraudSystemConfig()
