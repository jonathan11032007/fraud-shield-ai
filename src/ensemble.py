"""
================================================================================
MODUL 5: HYBRID STACKING ENSEMBLE & OPTIMASI BISNIS (ensemble.py)
================================================================================
Bagaimana perusahaan raksasa menggabungkan Machine Learning + Deep Learning
menjadi satu keputusan bisnis yang menguntungkan secara finansial?

1. Stacking Meta-Learner & Probability Calibration:
   - Model ML (LightGBM + XGBoost) hebat menangkap aturan batas angka tajam.
   - Model DL (PyTorch Transformer) hebat membaca urutan riwayat transaksi user.
   - Kita melatih "Hakim Ketua" (Logistic Regression Meta-Learner) pada sinyal
     log-odds kedua model di Validation Set. Hakim Ketua ini sekaligus melakukan
     **Kalibrasi Probabilitas**, sehingga skor 0.80 benar-benar berarti ~80%
     kemungkinan penipuan nyata!

2. Business Cost-Benefit Threshold Optimization (Bukan Asal Tebak 0.50!):
   Pemula biasanya memblokir transaksi jika `probabilitas >= 0.50`.
   Di perusahaan nyata, memblokir pelanggan jujur menimbulkan biaya komplain &
   kehilangan loyalitas (`false_positive_cost_idr`), sedangkan meloloskan penipu
   merugikan sebesar nominal transaksi! Modul ini mencari ambang batas (`threshold`)
   yang **memaksimalkan penghematan Rupiah bersih**.

3. Kebijakan 3 Tingkat (3-Tier Frictionless Risk Engine ala Stripe Radar / GoPay):
   - `APPROVE`     : Skor rendah -> Transaksi mulus dalam hitungan milidetik.
   - `STEP_UP_OTP` : Skor menengah -> Minta FaceID / PIN / OTP WhatsApp tambahan.
   - `BLOCK`       : Skor tinggi -> Blokir otomatis & kirim peringatan keamanan.
================================================================================
"""

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any, Dict, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

from src.config import ARTIFACTS_DIR, DEFAULT_CONFIG, FraudSystemConfig
from src.data_pipeline import TabularAndSequencePreprocessor
from src.dl_transformer import EnterpriseDeepTransformerTrainer
from src.ml_gbdt import EnterpriseGBDTModel


def _safe_logit(probs: np.ndarray) -> np.ndarray:
    """
    Mengubah probabilitas (0..1) menjadi skala log-odds (-tak_hingga .. +tak_hingga).
    Mengapa? Karena penggabungan linier di ruang log-odds secara matematis jauh lebih
    akurat dibanding merata-ratakan persentase mentah secara langsung.
    """
    clipped = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


@dataclass
class EvaluationReport:
    """Ringkasan metrik teknis (AI) sekaligus metrik dampak bisnis (Rupiah)."""
    model_name: str
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    threshold: float
    fraud_caught: int
    fraud_missed: int
    false_alarms: int
    net_rupiah_saved: float


class HybridFraudEnsemble:
    """
    Hakim Ketua (Stacking Meta-Learner) yang memadukan prediksi GBDT (ML) dan
    PyTorch Transformer (DL), lengkap dengan penentuan ambang batas bisnis.
    """

    def __init__(self, config: FraudSystemConfig = DEFAULT_CONFIG):
        self.config = config
        self.meta_learner = LogisticRegression(random_state=config.random_seed)
        self.block_threshold: float = 0.50
        self.step_up_threshold: float = 0.20
        self.ml_weight_share: float = 0.50
        self.dl_weight_share: float = 0.50

    def _build_meta_features(self, ml_probs: np.ndarray, dl_probs: np.ndarray) -> np.ndarray:
        """Menyusun matriks input untuk Hakim Ketua dari log-odds ML dan DL."""
        ml_logit = _safe_logit(ml_probs)
        dl_logit = _safe_logit(dl_probs)
        return np.column_stack([ml_logit, dl_logit])

    def fit_meta_and_thresholds(
        self,
        val_ml_probs: np.ndarray,
        val_dl_probs: np.ndarray,
        y_val: np.ndarray,
        val_amounts_idr: np.ndarray,
    ) -> "HybridFraudEnsemble":
        """
        1. Melatih Logistic Regression Meta-Learner di Validation Set.
        2. Mencari threshold `BLOCK` yang menghasilkan Penghematan Rupiah tertinggi.
        """
        X_meta_val = self._build_meta_features(val_ml_probs, val_dl_probs)
        self.meta_learner.fit(X_meta_val, y_val)

        # Hitung porsi kontribusi relatif antara ML vs DL untuk transparansi edukasi
        coefs = np.maximum(self.meta_learner.coef_[0], 0.0)
        total_coef = float(np.sum(coefs))
        if total_coef > 0:
            self.ml_weight_share = round(float(coefs[0] / total_coef), 4)
            self.dl_weight_share = round(float(coefs[1] / total_coef), 4)

        # Cari ambang batas (threshold) paling menguntungkan secara bisnis
        calibrated_val_probs = self.predict_proba(val_ml_probs, val_dl_probs)
        best_thr = 0.50
        best_net_savings = -1e18

        for thr in np.linspace(0.10, 0.85, 76):
            preds = (calibrated_val_probs >= thr).astype(int)
            caught_mask = (preds == 1) & (y_val == 1)
            fp_mask = (preds == 1) & (y_val == 0)

            saved_idr = float(np.sum(val_amounts_idr[caught_mask]) * self.config.fraud_recovery_rate)
            fp_cost_idr = float(np.sum(fp_mask) * self.config.false_positive_cost_idr)
            net_savings = saved_idr - fp_cost_idr

            if net_savings > best_net_savings:
                best_net_savings = net_savings
                best_thr = float(thr)

        self.block_threshold = round(best_thr, 3)
        # Zona STEP_UP_OTP ditetapkan pada separuh dari ambang blokir (minimal 0.12)
        self.step_up_threshold = round(max(self.block_threshold * 0.45, 0.12), 3)
        return self

    def predict_proba(self, ml_probs: np.ndarray, dl_probs: np.ndarray) -> np.ndarray:
        """Menghasilkan probabilitas penipuan akhir yang sudah terkalibrasi (0.0 - 1.0)."""
        X_meta = self._build_meta_features(ml_probs, dl_probs)
        return self.meta_learner.predict_proba(X_meta)[:, 1].astype(np.float32)

    def decide_action(self, calibrated_prob: float) -> str:
        """Menentukan tindakan otomatis sistem pembayaran berdasarkan tingkat risiko."""
        if calibrated_prob >= self.block_threshold:
            return "BLOCK"
        if calibrated_prob >= self.step_up_threshold:
            return "STEP_UP_OTP"
        return "APPROVE"


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts_idr: np.ndarray,
    threshold: float,
    config: FraudSystemConfig = DEFAULT_CONFIG,
) -> EvaluationReport:
    """
    Mengevaluasi performa model secara menyeluruh baik dari kacamata Data Science
    (ROC-AUC, PR-AUC, F1) maupun kacamata Direktur Keuangan / CFO (Rupiah Diselamatkan).
    """
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    caught_mask = (preds == 1) & (y_true == 1)
    saved_idr = float(np.sum(amounts_idr[caught_mask]) * config.fraud_recovery_rate)
    fp_cost_idr = float(fp * config.false_positive_cost_idr)
    net_saved = saved_idr - fp_cost_idr

    return EvaluationReport(
        model_name=model_name,
        roc_auc=round(float(roc_auc_score(y_true, probs)), 4),
        pr_auc=round(float(average_precision_score(y_true, probs)), 4),
        precision=round(float(precision_score(y_true, preds, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, preds, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, preds, zero_division=0)), 4),
        threshold=round(float(threshold), 3),
        fraud_caught=int(tp),
        fraud_missed=int(fn),
        false_alarms=int(fp),
        net_rupiah_saved=round(net_saved, 2),
    )


def save_production_artifacts(
    preprocessor: TabularAndSequencePreprocessor,
    ml_model: EnterpriseGBDTModel,
    dl_trainer: EnterpriseDeepTransformerTrainer,
    ensemble: HybridFraudEnsemble,
    metrics_summary: Dict[str, Any],
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Path:
    """
    Menyimpan seluruh komponen model ke disk agar siap dimuat oleh server FastAPI
    tanpa perlu melatih ulang setiap kali server dinyalakan.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Simpan bobot PyTorch secara terpisah menggunakan standar `state_dict`
    torch_path = artifacts_dir / "dl_transformer_weights.pt"
    torch.save(
        {
            "state_dict": dl_trainer.model.state_dict(),
            "cat_cardinalities": dl_trainer.cat_cardinalities,
            "n_num_features": dl_trainer.n_num_features,
            "n_seq_features": dl_trainer.n_seq_features,
            "config": dl_trainer.config,
        },
        torch_path,
    )

    bundle_path = artifacts_dir / "fraud_shield_bundle.pkl"
    with open(bundle_path, "wb") as f:
        pickle.dump(
            {
                "preprocessor": preprocessor,
                "ml_model": ml_model,
                "ensemble": ensemble,
                "torch_weights_filename": torch_path.name,
                "metrics_summary": metrics_summary,
            },
            f,
        )
    return bundle_path


def load_production_artifacts(
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Tuple[
    TabularAndSequencePreprocessor,
    EnterpriseGBDTModel,
    EnterpriseDeepTransformerTrainer,
    HybridFraudEnsemble,
    Dict[str, Any],
]:
    """Memuat seluruh artefak yang sudah dilatih untuk melayani request real-time."""
    bundle_path = artifacts_dir / "fraud_shield_bundle.pkl"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Artefak model belum ditemukan di {bundle_path}. "
            "Jalankan `python3 train_pipeline.py` terlebih dahulu!"
        )

    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    weights_name = bundle.get("torch_weights_filename", "dl_transformer_weights.pt")
    torch_weights_path = artifacts_dir / Path(weights_name).name
    torch_ckpt = torch.load(torch_weights_path, map_location="cpu", weights_only=False)
    dl_trainer = EnterpriseDeepTransformerTrainer(
        cat_cardinalities=torch_ckpt["cat_cardinalities"],
        n_num_features=torch_ckpt["n_num_features"],
        n_seq_features=torch_ckpt["n_seq_features"],
        config=torch_ckpt["config"],
    )
    dl_trainer.model.load_state_dict(torch_ckpt["state_dict"])
    dl_trainer.model.eval()

    return (
        bundle["preprocessor"],
        bundle["ml_model"],
        dl_trainer,
        bundle["ensemble"],
        bundle["metrics_summary"],
    )
