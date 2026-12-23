"""
================================================================================
MODUL 2: PIPELINE DATA & FEATURE ENGINEERING NYATA (data_pipeline.py)
================================================================================
Di perusahaan seperti Stripe, PayPal, dan GoTo Financial, 70% kesuksesan sistem
AI ditentukan oleh kualitas Feature Engineering dan pencegahan "Data Leakage"
(kebocoran data masa depan ke masa lalu).

Apa saja konsep industri penting yang dipraktikkan di file ini?
1. Simulasi Pola Serangan Nyata:
   - Account Takeover (ATO): Penipu tes transaksi kecil dulu, lalu kuras saldo
     besar beberapa menit kemudian dari perangkat baru (pola berurutan/sequence!).
   - Velocity Bot Attack: Transaksi beruntun sangat cepat dengan IP mencurigakan.
   - Impossible Travel: Transaksi mendadak ratusan km dari lokasi biasa user.
2. Causal / Point-in-Time Feature Engineering:
   Rata-rata belanja user dihitung HANYA dari riwayat transaksi SEBELUM transaksi
   saat ini terjadi, sehingga mustahil "mengintip masa depan".
3. Time-Based Split (Pembagian Berbasis Waktu):
   Model dilatih pada transaksi awal (70%), divalidasi pada periode menengah (15%),
   dan diuji pada periode terbaru (15%) — persis seperti kondisi produksi nyata.
4. Konsistensi Training & Serving (Anti Training-Serving Skew):
   Menyediakan `TabularPreprocessor` yang sama untuk pelatihan maupun REST API.
================================================================================
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_CONFIG, FraudSystemConfig


@dataclass
class PreparedDatasets:
    """
    Wadah rapi yang menyimpan seluruh hasil olahan data untuk:
    - Model Machine Learning Tabular (LightGBM / XGBoost)
    - Model Deep Learning (PyTorch FT-Transformer + Sequence History)
    """
    # DataFrame asli (berguna untuk inspeksi, analisis bisnis, & perhitungan rupiah)
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame

    # Matriks fitur untuk GBDT (menggabungkan kategori ter-encode + numerik asli)
    X_train_ml: pd.DataFrame
    X_val_ml: pd.DataFrame
    X_test_ml: pd.DataFrame

    # Tensor/Array khusus Deep Learning:
    # 1) Fitur kategori sebagai indeks integer (untuk Embedding Layer)
    X_train_cat: np.ndarray
    X_val_cat: np.ndarray
    X_test_cat: np.ndarray

    # 2) Fitur numerik yang sudah dinormalisasi (StandardScaler: rata-rata 0, std 1)
    X_train_num: np.ndarray
    X_val_num: np.ndarray
    X_test_num: np.ndarray

    # 3) Tensor Urutan Riwayat Transaksi: bentuk (jumlah_data, seq_len, jumlah_fitur_seq)
    #    Inilah kekuatan utama Deep Learning dibanding ML biasa!
    X_train_seq: np.ndarray
    X_val_seq: np.ndarray
    X_test_seq: np.ndarray

    # Label target: 0 = Transaksi Aman (Legitimate), 1 = Penipuan (Fraud)
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray


class TabularAndSequencePreprocessor:
    """
    Pengubah data mentah menjadi format angka siap pakai untuk ML & DL.

    PENTING (Aturan Emas Industri):
    `fit()` HANYA boleh dipanggil pada data TRAIN!
    Data Validation, Test, dan request live di FastAPI hanya boleh memanggil
    `transform()` menggunakan statistik dari data Train.
    """

    def __init__(self, config: FraudSystemConfig = DEFAULT_CONFIG):
        self.config = config
        self.cat_mappings: Dict[str, Dict[str, int]] = {}
        self.cat_cardinalities: List[int] = []
        self.num_scaler = StandardScaler()
        self.seq_scaler = StandardScaler()
        self.ml_feature_names: List[str] = []

    def fit(self, train_df: pd.DataFrame, train_seq_raw: np.ndarray) -> "TabularAndSequencePreprocessor":
        """Mempelajari kamus kategori dan skala angka HANYA dari data latihan."""
        self.cat_mappings = {}
        self.cat_cardinalities = []

        for col in self.config.categorical_cols:
            unique_vals = sorted(train_df[col].astype(str).unique().tolist())
            # Indeks 0 dicadangkan untuk kategori asing/baru ("<UNK>") yang mungkin muncul di produksi
            mapping = {val: idx + 1 for idx, val in enumerate(unique_vals)}
            self.cat_mappings[col] = mapping
            self.cat_cardinalities.append(len(unique_vals) + 1)

        # Pelajari rata-rata (mean) dan simpangan baku (std) fitur numerik
        self.num_scaler.fit(train_df[self.config.numerical_cols].values.astype(np.float32))

        # Pelajari skala untuk tensor urutan riwayat (diratakan sementara ke 2D untuk StandardScaler)
        n_samples, seq_len, n_seq_feats = train_seq_raw.shape
        self.seq_scaler.fit(train_seq_raw.reshape(n_samples * seq_len, n_seq_feats))

        self.ml_feature_names = self.config.categorical_cols + self.config.numerical_cols
        return self

    def transform_tabular(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Mengubah DataFrame transaksi menjadi 3 keluaran:
        1. `X_ml` (DataFrame untuk LightGBM/XGBoost)
        2. `X_cat` (Array integer untuk Embedding Layer PyTorch)
        3. `X_num` (Array float terstandarisasi untuk PyTorch)
        """
        cat_arrays = []
        ml_dict = {}

        for col in self.config.categorical_cols:
            mapping = self.cat_mappings[col]
            encoded = df[col].astype(str).map(lambda x: mapping.get(x, 0)).values.astype(np.int64)
            cat_arrays.append(encoded)
            ml_dict[col] = encoded

        for col in self.config.numerical_cols:
            ml_dict[col] = df[col].values.astype(np.float32)

        X_ml = pd.DataFrame(ml_dict, columns=self.ml_feature_names)
        X_cat = np.column_stack(cat_arrays).astype(np.int64)
        X_num = self.num_scaler.transform(df[self.config.numerical_cols].values.astype(np.float32)).astype(np.float32)
        return X_ml, X_cat, X_num

    def transform_sequence(self, seq_raw: np.ndarray) -> np.ndarray:
        """Menstandarisasi tensor urutan 3D: (batch, seq_len, features)."""
        n_samples, seq_len, n_seq_feats = seq_raw.shape
        flat = seq_raw.reshape(n_samples * seq_len, n_seq_feats)
        scaled = self.seq_scaler.transform(flat).reshape(n_samples, seq_len, n_seq_feats)
        return scaled.astype(np.float32)


def generate_realistic_fintech_transactions(config: FraudSystemConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """
    Membangun dataset simulasi pembayaran digital (QRIS, E-Wallet, Kartu Kredit, VA)
    yang meniru pola perilaku nyata pelanggan & sindikat penipu di Asia Tenggara.
    """
    rng = np.random.default_rng(config.random_seed)

    categories = ["groceries", "food_delivery", "electronics", "travel", "gift_card", "crypto_exchange"]
    cat_probs_normal = [0.30, 0.36, 0.12, 0.12, 0.06, 0.04]

    payment_methods = ["qris", "ewallet_balance", "credit_card", "virtual_account"]
    pay_probs_normal = [0.40, 0.30, 0.15, 0.15]

    devices = ["android", "ios", "web_desktop", "emulator"]
    dev_probs_normal = [0.58, 0.28, 0.13, 0.01]

    # Profil dasar masing-masing user (tiap orang punya daya beli kebiasaan berbeda)
    user_base_spend = rng.lognormal(mean=11.3, sigma=0.65, size=config.n_users)  # ~Rp80.000 - Rp350.000
    user_primary_device = rng.choice(["android", "ios"], size=config.n_users, p=[0.68, 0.32])

    # Buat daftar waktu transaksi berurutan selama 30 hari
    timestamps_sec = np.sort(rng.integers(0, 30 * 24 * 3600, size=config.n_transactions))

    # Lacak user yang sedang diserang Account Takeover:
    # user_id -> timestamp kapan penipu melakukan transaksi pancingan (probing)
    active_ato_probe_ts: Dict[int, int] = {}

    records = []
    for tx_id in range(config.n_transactions):
        ts = int(timestamps_sec[tx_id])
        hour_of_day = (ts // 3600) % 24
        is_night = int(0 <= hour_of_day <= 4)

        # Jika ada akun yang baru di-probe 1 s.d. 20 menit lalu, penipu segera menguras akun tersebut!
        ready_ato_users = [
            u for u, probe_t in active_ato_probe_ts.items()
            if 60 <= (ts - probe_t) <= 1200
        ]
        if ready_ato_users and rng.random() < 0.75:
            user_id = int(ready_ato_users[0])
            in_ato_drain_stage = True
            del active_ato_probe_ts[user_id]
        else:
            user_id = int(rng.integers(0, config.n_users))
            in_ato_drain_stage = False

        base_spend = user_base_spend[user_id]

        # Default perilaku transaksi normal
        merchant_cat = str(rng.choice(categories, p=cat_probs_normal))
        pay_method = str(rng.choice(payment_methods, p=pay_probs_normal))
        is_new_device = int(rng.random() < 0.06)
        device_type = user_primary_device[user_id] if not is_new_device else str(rng.choice(devices, p=dev_probs_normal))

        amount_idr = float(np.clip(base_spend * rng.lognormal(0.0, 0.55), 10_000, 25_000_000))
        distance_km = float(np.abs(rng.exponential(scale=8.0)))
        ip_risk = float(rng.beta(1.3, 12.0))
        failed_pins = int(rng.choice([0, 1, 2], p=[0.93, 0.06, 0.01]))
        is_fraud = 0
        fraud_pattern = "legitimate"

        if in_ato_drain_stage:
            # TAHAP 2 ACCOUNT TAKEOVER: Selang 1-20 menit setelah tes kecil berhasil, penipu menguras saldo!
            merchant_cat = str(rng.choice(["crypto_exchange", "gift_card", "electronics"], p=[0.45, 0.35, 0.20]))
            pay_method = str(rng.choice(["ewallet_balance", "credit_card"], p=[0.6, 0.4]))
            is_new_device = 1
            device_type = str(rng.choice(["emulator", "web_desktop", "android"], p=[0.30, 0.40, 0.30]))
            amount_idr = float(np.clip(base_spend * rng.uniform(2.8, 7.5), 400_000, 30_000_000))
            distance_km = float(rng.uniform(15.0, 450.0))
            ip_risk = float(rng.beta(3.2, 3.0))
            failed_pins = int(rng.choice([0, 1, 2, 3], p=[0.35, 0.35, 0.20, 0.10]))
            is_fraud = int(rng.random() < 0.90)
            fraud_pattern = "ato_drain" if is_fraud else "legitimate_high_spend"

        else:
            roll = rng.random()
            if roll < 0.032:
                # TAHAP 1 ACCOUNT TAKEOVER (Card/Account Probing):
                # Penipu tes nominal kecil Rp10rb-28rb dari device baru sebelum kuras saldo!
                active_ato_probe_ts[user_id] = ts
                merchant_cat = str(rng.choice(["gift_card", "food_delivery", "groceries"], p=[0.5, 0.25, 0.25]))
                is_new_device = 1
                device_type = str(rng.choice(["web_desktop", "emulator", "android"], p=[0.45, 0.25, 0.30]))
                amount_idr = float(rng.uniform(10_000, 28_000))
                distance_km = float(rng.uniform(25.0, 350.0))
                ip_risk = float(rng.beta(3.8, 3.0))
                failed_pins = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
                is_fraud = int(rng.random() < 0.72)
                fraud_pattern = "ato_probe" if is_fraud else "legitimate"

            elif roll < 0.055:
                # SERANGAN BOT / VELOCITY & HIGH-RISK IP:
                merchant_cat = str(rng.choice(["gift_card", "crypto_exchange", "electronics"], p=[0.45, 0.35, 0.20]))
                pay_method = str(rng.choice(["credit_card", "ewallet_balance"], p=[0.65, 0.35]))
                amount_idr = float(np.clip(base_spend * rng.uniform(2.2, 6.5), 250_000, 20_000_000))
                distance_km = float(rng.uniform(50.0, 900.0))
                ip_risk = float(rng.beta(5.0, 2.0))
                is_new_device = int(rng.random() < 0.75)
                failed_pins = int(rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))
                is_fraud = int(rng.random() < 0.82)
                fraud_pattern = "velocity_or_geo_anomaly" if is_fraud else "legitimate_travel"

            elif roll < 0.085:
                # TRANSAKSI JUJUR TAPI MIRIP ANOMALI (Hard Negative — User sedang liburan / belanja elektronik):
                # Sangat penting agar model belajar membedakan pembeli sah vs penipu!
                merchant_cat = str(rng.choice(["travel", "electronics"], p=[0.55, 0.45]))
                amount_idr = float(np.clip(base_spend * rng.uniform(2.5, 6.0), 350_000, 18_000_000))
                distance_km = float(rng.uniform(30.0, 500.0))
                ip_risk = float(rng.beta(1.8, 7.0))
                is_new_device = int(rng.random() < 0.15)
                is_fraud = int(rng.random() < 0.08)
                fraud_pattern = "subtle_fraud" if is_fraud else "legitimate_vacation"

        records.append({
            "tx_id": tx_id,
            "user_id": user_id,
            "timestamp_sec": ts,
            "amount_idr": round(amount_idr, 2),
            "merchant_category": merchant_cat,
            "payment_method": pay_method,
            "device_type": device_type,
            "distance_from_home_km": round(distance_km, 2),
            "is_new_device": is_new_device,
            "is_night_tx": is_night,
            "ip_risk_score": round(ip_risk, 4),
            "failed_pin_attempts": failed_pins,
            "is_fraud": is_fraud,
            "fraud_pattern": fraud_pattern,
        })

    return pd.DataFrame(records)


def engineer_point_in_time_features(
    raw_df: pd.DataFrame,
    config: FraudSystemConfig = DEFAULT_CONFIG,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Melakukan Feature Engineering secara kronologis (Point-in-Time) & membangun
    tensor urutan `seq_len` transaksi terakhir untuk tiap user.

    Analogi Sederhana:
    Bayangkan Anda satpam bank yang memeriksa transaksi ke-10 seorang nasabah.
    Anda HANYA boleh melihat catatan transaksi ke-1 sampai ke-9 nasabah tersebut,
    tidak boleh melihat transaksi ke-11 yang belum terjadi!
    """
    df = raw_df.sort_values("timestamp_sec").reset_index(drop=True).copy()
    n = len(df)
    seq_cols = config.sequence_feature_cols
    n_seq_feats = len(seq_cols)

    # Siapkan array hasil perhitungan fitur historis
    amount_log_arr = np.log1p(df["amount_idr"].values).astype(np.float32)
    amount_ratio_arr = np.ones(n, dtype=np.float32)
    velocity_1h_arr = np.zeros(n, dtype=np.float32)
    time_since_prev_arr = np.full(n, 24.0 * 60.0, dtype=np.float32)  # Default 24 jam jika transaksi pertama

    # Tensor 3D untuk Deep Learning Sequence: (jumlah_transaksi, seq_len, jumlah_fitur_sequence)
    sequences = np.zeros((n, config.seq_len, n_seq_feats), dtype=np.float32)

    # Buku catatan per user selama simulasi berjalan detik demi detik
    user_amount_sum: Dict[int, float] = {}
    user_tx_count: Dict[int, int] = {}
    user_recent_timestamps: Dict[int, List[int]] = {}
    user_seq_buffer: Dict[int, List[List[float]]] = {}

    # Ambil kolom sebagai array NumPy agar perulangan 12.000 baris selesai dalam < 0.15 detik!
    users = df["user_id"].values
    timestamps = df["timestamp_sec"].values
    amounts = df["amount_idr"].values
    distances = df["distance_from_home_km"].values
    new_devices = df["is_new_device"].values
    ip_risks = df["ip_risk_score"].values

    for i in range(n):
        uid = int(users[i])
        ts = int(timestamps[i])
        amt = float(amounts[i])

        # 1. Hitung rasio nominal terhadap rata-rata historis user (SEBELUM transaksi ini)
        prev_count = user_tx_count.get(uid, 0)
        if prev_count > 0:
            prev_avg = user_amount_sum[uid] / prev_count
            amount_ratio_arr[i] = float(np.clip(amt / max(prev_avg, 1_000.0), 0.05, 30.0))
        else:
            amount_ratio_arr[i] = 1.0

        # 2. Hitung jeda waktu dari transaksi sebelumnya & jumlah transaksi dalam 1 jam (3600 detik) terakhir
        recent_ts = user_recent_timestamps.get(uid, [])
        if recent_ts:
            delta_min = (ts - recent_ts[-1]) / 60.0
            time_since_prev_arr[i] = float(np.clip(delta_min, 0.05, 7 * 24 * 60.0))
            # Bersihkan timestamp yang sudah lebih tua dari 1 jam
            recent_ts = [t for t in recent_ts if (ts - t) <= 3600]
            velocity_1h_arr[i] = float(len(recent_ts))

        # 3. Susun vektor fitur transaksi saat ini untuk dimasukkan ke jendela urutan (Sequence Window)
        current_step_vec = [
            float(amount_log_arr[i]),
            float(amount_ratio_arr[i]),
            float(distances[i]),
            float(new_devices[i]),
            float(ip_risks[i]),
            float(np.log1p(time_since_prev_arr[i])),  # Gunakan log menit agar skala stabil untuk jaringan saraf
        ]

        hist_buf = user_seq_buffer.get(uid, [])
        # Gabungkan maksimal (seq_len - 1) transaksi masa lalu + transaksi saat ini di posisi paling kanan
        window = (hist_buf[-(config.seq_len - 1):] + [current_step_vec]) if config.seq_len > 1 else [current_step_vec]

        # Left-padding dengan angka 0 jika riwayat user belum mencapai `seq_len` (misal user baru)
        pad_offset = config.seq_len - len(window)
        for step_idx, vec in enumerate(window):
            sequences[i, pad_offset + step_idx, :] = vec

        # 4. PERBARUI buku catatan user SETELAH fitur selesai dihitung (Anti-Data Leakage!)
        user_amount_sum[uid] = user_amount_sum.get(uid, 0.0) + amt
        user_tx_count[uid] = prev_count + 1
        recent_ts.append(ts)
        user_recent_timestamps[uid] = recent_ts
        hist_buf.append(current_step_vec)
        user_seq_buffer[uid] = hist_buf[-config.seq_len:]

    # Simpan kolom-kolom baru ke dalam DataFrame
    df["amount_log"] = amount_log_arr
    df["amount_vs_user_avg"] = amount_ratio_arr
    df["tx_velocity_1h"] = velocity_1h_arr
    # Simpan time_since_prev_tx_min dalam skala log1p agar ramah untuk ML & DL
    df["time_since_prev_tx_min"] = np.log1p(time_since_prev_arr).astype(np.float32)

    return df, sequences


def build_datasets(
    config: FraudSystemConfig = DEFAULT_CONFIG,
) -> Tuple[PreparedDatasets, TabularAndSequencePreprocessor]:
    """
    Fungsi orkestrasi satu pintu:
    Simulasi Data -> Point-in-Time Feature Engineering -> Time-Based Split -> Preprocessing.
    """
    raw_df = generate_realistic_fintech_transactions(config)
    feat_df, seq_all = engineer_point_in_time_features(raw_df, config)

    # Pembagian berbasis urutan waktu (Time-Based Split)
    n_total = len(feat_df)
    train_end = int(n_total * config.train_ratio)
    val_end = int(n_total * (config.train_ratio + config.val_ratio))

    train_df = feat_df.iloc[:train_end].reset_index(drop=True)
    val_df = feat_df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = feat_df.iloc[val_end:].reset_index(drop=True)

    seq_train_raw = seq_all[:train_end]
    seq_val_raw = seq_all[train_end:val_end]
    seq_test_raw = seq_all[val_end:]

    # Fit Preprocessor HANYA pada Train Set!
    preprocessor = TabularAndSequencePreprocessor(config).fit(train_df, seq_train_raw)

    X_train_ml, X_train_cat, X_train_num = preprocessor.transform_tabular(train_df)
    X_val_ml, X_val_cat, X_val_num = preprocessor.transform_tabular(val_df)
    X_test_ml, X_test_cat, X_test_num = preprocessor.transform_tabular(test_df)

    X_train_seq = preprocessor.transform_sequence(seq_train_raw)
    X_val_seq = preprocessor.transform_sequence(seq_val_raw)
    X_test_seq = preprocessor.transform_sequence(seq_test_raw)

    datasets = PreparedDatasets(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        X_train_ml=X_train_ml,
        X_val_ml=X_val_ml,
        X_test_ml=X_test_ml,
        X_train_cat=X_train_cat,
        X_val_cat=X_val_cat,
        X_test_cat=X_test_cat,
        X_train_num=X_train_num,
        X_val_num=X_val_num,
        X_test_num=X_test_num,
        X_train_seq=X_train_seq,
        X_val_seq=X_val_seq,
        X_test_seq=X_test_seq,
        y_train=train_df["is_fraud"].values.astype(np.int64),
        y_val=val_df["is_fraud"].values.astype(np.int64),
        y_test=test_df["is_fraud"].values.astype(np.int64),
    )
    return datasets, preprocessor
