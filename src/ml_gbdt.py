"""
================================================================================
MODUL 3: MACHINE LEARNING TABULAR — LIGHTGBM & XGBOOST (ml_gbdt.py)
================================================================================
Mengapa hampir semua perusahaan besar (Stripe, PayPal, GoTo, Shopee, Bank Digital)
menggunakan LightGBM dan XGBoost untuk data tabel (tabular)?

1. Analogi Cara Kerja (Gradient Boosted Decision Trees / GBDT):
   Bayangkan sebuah "Tim Detektif Berantai" berisi 300 detektif:
   - Detektif #1 membuat aturan kasar (misal: "Jika IP mencurigakan > 0.7 -> curiga").
   - Pasti masih ada penipu licik yang lolos.
   - Detektif #2 TIDAK mengulang dari awal, melainkan FOKUS mempelajari transaksi
     yang salah ditebak oleh Detektif #1 (inilah makna kata "Gradient Boosting"!).
   - Begitu seterusnya hingga ratusan pohon bekerja sama secara presisi.

2. Mengapa Menggabungkan LightGBM + XGBoost?
   - LightGBM (buatan Microsoft) menumbuhkan pohon secara *Leaf-wise* (fokus ke
     cabang paling berisiko, super cepat).
   - XGBoost menumbuhkan pohon secara *Depth-wise* (seimbang per tingkat kedalaman,
     sangat stabil terhadap noise).
   - Menggabungkan keduanya adalah resep standar pemenang kompetisi Kaggle & sistem
     produksi FinTech kelas dunia.

3. Explainable AI (XAI) Bawaan (TreeSHAP Contributions):
   Regulator keuangan (seperti OJK & Bank Indonesia) melarang sistem "kotak hitam"
   yang memblokir akun nasabah tanpa alasan. Di bawah ini, kita memakai fitur
   `pred_contrib=True` (algoritma TreeSHAP eksak di dalam LightGBM) untuk melihat
   fitur mana yang paling mendorong skor risiko naik atau turun pada tiap transaksi!
================================================================================
"""

from typing import Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import DEFAULT_CONFIG, FraudSystemConfig


class EnterpriseGBDTModel:
    """
    Pembungkus (Wrapper) bersih yang melatih duet LightGBM + XGBoost,
    menangani ketimpangan kelas (Imbalanced Data), melakukan Early Stopping,
    serta menghasilkan penjelasan keputusan per transaksi (Local Explainability).
    """

    def __init__(self, config: FraudSystemConfig = DEFAULT_CONFIG):
        self.config = config
        self.lgb_model: lgb.LGBMClassifier | None = None
        self.xgb_model: xgb.XGBClassifier | None = None
        self.feature_names: List[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> "EnterpriseGBDTModel":
        """
        Melatih LightGBM dan XGBoost dengan pengawasan Validation Set.
        """
        self.feature_names = list(X_train.columns)

        # Hitung bobot penyeimbang kelas (scale_pos_weight):
        # Jika transaksi aman = 9.500 dan fraud = 500, maka rasio = 19.0.
        # Artinya: 1 kesalahan melewatkan penipu diberi penalti setara 19 transaksi biasa,
        # sehingga model tidak malas menebak "semua transaksi aman"!
        n_pos = max(int(np.sum(y_train == 1)), 1)
        n_neg = int(np.sum(y_train == 0))
        pos_weight = float(np.sqrt(n_neg / n_pos))  # Akar kuadrat menjaga probabilitas tetap terkalibrasi baik

        # ---------------------------------------------------------------------
        # A. LATIH LIGHTGBM (Leaf-wise Gradient Boosting)
        # ---------------------------------------------------------------------
        self.lgb_model = lgb.LGBMClassifier(
            n_estimators=self.config.gbdt_n_estimators,
            learning_rate=self.config.gbdt_learning_rate,
            max_depth=self.config.gbdt_max_depth,
            num_leaves=24,                 # Maksimal daun per pohon (< 2^max_depth agar tidak overfitting)
            subsample_for_bin=50_000,
            colsample_bytree=0.85,         # Tiap pohon hanya mengintip 85% fitur acak (keragaman pohon)
            subsample=0.85,                # Tiap pohon melihat 85% sampel data
            scale_pos_weight=pos_weight,
            random_state=self.config.random_seed,
            n_jobs=-1,
            verbose=-1,
        )

        self.lgb_model.fit(
            X_train,
            y_train,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="average_precision",  # PR-AUC: metrik terbaik untuk kasus fraud yang langka!
            callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)],
        )

        # ---------------------------------------------------------------------
        # B. LATIH XGBOOST (Depth-wise Regularized Gradient Boosting)
        # ---------------------------------------------------------------------
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=self.config.gbdt_n_estimators,
            learning_rate=self.config.gbdt_learning_rate,
            max_depth=self.config.gbdt_max_depth,
            colsample_bytree=0.85,
            subsample=0.85,
            reg_alpha=0.5,                 # Regularisasi L1 (memangkas cabang pohon yang tidak penting)
            reg_lambda=1.5,                # Regularisasi L2 (menstabilkan bobot daun)
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",           # Area Under Precision-Recall Curve
            early_stopping_rounds=35,
            random_state=self.config.random_seed,
            n_jobs=-1,
        )

        self.xgb_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Menghasilkan probabilitas penipuan (0.0 s.d. 1.0) dari rata-rata
        keputusan LightGBM (50%) + XGBoost (50%).
        """
        if self.lgb_model is None or self.xgb_model is None:
            raise RuntimeError("Model GBDT belum dilatih! Panggil .fit() terlebih dahulu.")

        lgb_probs = self.lgb_model.predict_proba(X)[:, 1]
        xgb_probs = self.xgb_model.predict_proba(X)[:, 1]
        return (0.5 * lgb_probs + 0.5 * xgb_probs).astype(np.float32)

    def get_global_feature_importance(self) -> pd.DataFrame:
        """
        Menampilkan peringkat fitur paling berpengaruh secara keseluruhan di perusahaan.
        Sangat berguna bagi tim Risk Analyst untuk memahami tren serangan terbaru.
        """
        if self.lgb_model is None or self.xgb_model is None:
            raise RuntimeError("Model GBDT belum dilatih!")

        # Normalisasi skor kepentingan tiap model agar bisa dirata-ratakan secara adil
        lgb_imp = self.lgb_model.feature_importances_.astype(np.float64)
        lgb_imp = lgb_imp / max(lgb_imp.sum(), 1e-9)

        xgb_imp = self.xgb_model.feature_importances_.astype(np.float64)
        xgb_imp = xgb_imp / max(xgb_imp.sum(), 1e-9)

        combined = 0.5 * lgb_imp + 0.5 * xgb_imp
        df_imp = pd.DataFrame({
            "feature": self.feature_names,
            "lgbm_share": np.round(lgb_imp * 100, 2),
            "xgboost_share": np.round(xgb_imp * 100, 2),
            "combined_importance_pct": np.round(combined * 100, 2),
        }).sort_values("combined_importance_pct", ascending=False).reset_index(drop=True)
        return df_imp

    def explain_single_transaction(self, X_single: pd.DataFrame, top_k: int = 4) -> List[Dict[str, float | str]]:
        """
        EXPLAINABLE AI (TreeSHAP Exact Contributions):
        Menjelaskan ALASAN SPESIFIK mengapa 1 transaksi dianggap berbahaya atau aman.

        Cara baca output:
        - `shap_impact > 0`: Fitur ini MENDORONG skor risiko NAIK (indikasi bahaya).
        - `shap_impact < 0`: Fitur ini MENURUNKAN skor risiko (indikasi transaksi wajar).
        """
        if self.lgb_model is None:
            raise RuntimeError("Model LightGBM belum dilatih!")

        # `pred_contrib=True` menghitung nilai Shapley eksak untuk tiap fitur + 1 kolom bias di akhir
        contrib_matrix = self.lgb_model.predict(X_single, pred_contrib=True)
        shap_values = contrib_matrix[0][:-1]  # Buang kolom terakhir (base_value / rata-rata dasar)

        # Urutkan berdasarkan besarnya dampak positif pendorong risiko penipuan
        ranked_indices = np.argsort(np.abs(shap_values))[::-1][:top_k]

        reasons = []
        for idx in ranked_indices:
            feat_name = self.feature_names[int(idx)]
            impact = float(shap_values[int(idx)])
            feat_val = float(X_single.iloc[0, int(idx)])
            reasons.append({
                "feature": feat_name,
                "feature_value": round(feat_val, 4),
                "shap_log_odds_impact": round(impact, 4),
                "direction": "MENINGKATKAN_RISIKO" if impact > 0 else "MENURUNKAN_RISIKO",
            })
        return reasons
