"""
================================================================================
MODUL 6: PRODUCTION REAL-TIME MICROSERVICE — FASTAPI (api_server.py)
================================================================================
Model Machine Learning & Deep Learning sehebat apa pun tidak berguna bagi
perusahaan jika hanya berhenti di file latihan!

Di Stripe, PayPal, dan GoPay, model dibungkus menjadi **REST API Microservice**
berlatensi sangat rendah (< 15 milidetik per transaksi). Ketika pengguna menekan
tombol "Bayar Sekarang" di aplikasi HP:
1. Aplikasi pembayaran mengirim JSON transaksi ke `/score-transaction`.
2. Server mengekstrak fitur secara real-time memakai `preprocessor`.
3. LightGBM + XGBoost menghitung skor tabular & alasan utama (`TreeSHAP`).
4. PyTorch Transformer menghitung skor urutan perilaku & `Attention Weights`.
5. Hybrid Ensemble menggabungkan keduanya dan mengembalikan keputusan instan:
   `APPROVE`, `STEP_UP_OTP`, atau `BLOCK`!
================================================================================
"""

from contextlib import asynccontextmanager
import time
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR, DEFAULT_CONFIG
from src.ensemble import load_production_artifacts


# Penyimpanan model di memori RAM saat server menyala (agar tidak baca disk berulang kali)
_MODEL_REGISTRY: Dict[str, Any] = {}


def ensure_models_loaded() -> Dict[str, Any]:
    """Memuat model ke memori satu kali (Singleton Pattern)."""
    if not _MODEL_REGISTRY:
        preprocessor, ml_model, dl_trainer, ensemble, metrics = load_production_artifacts(ARTIFACTS_DIR)
        _MODEL_REGISTRY["preprocessor"] = preprocessor
        _MODEL_REGISTRY["ml_model"] = ml_model
        _MODEL_REGISTRY["dl_trainer"] = dl_trainer
        _MODEL_REGISTRY["ensemble"] = ensemble
        _MODEL_REGISTRY["metrics"] = metrics
    return _MODEL_REGISTRY


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Siklus hidup modern FastAPI: muat model otomatis saat server start."""
    if (ARTIFACTS_DIR / "fraud_shield_bundle.pkl").exists():
        ensure_models_loaded()
    yield
    _MODEL_REGISTRY.clear()


app = FastAPI(
    title="FraudShield AI — Hybrid ML + DL Risk Engine",
    description=(
        "API Deteksi Penipuan Real-Time bergaya Stripe Radar / GoPay yang memadukan "
        "LightGBM + XGBoost + PyTorch Dual-Stream Transformer dengan Explainable AI."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# =============================================================================
# SKEMA VALIDASI INPUT & OUTPUT (Pydantic v2 — Standar Industri Python Modern)
# =============================================================================
class HistoricalStepInput(BaseModel):
    """Satu langkah riwayat transaksi masa lalu milik user yang sama."""
    amount_idr: float = Field(..., gt=0, description="Nominal transaksi masa lalu (Rupiah)")
    amount_vs_user_avg: float = Field(1.0, gt=0, description="Rasio nominal terhadap rata-rata user saat itu")
    distance_from_home_km: float = Field(2.0, ge=0, description="Jarak dari lokasi biasa (km)")
    is_new_device: int = Field(0, ge=0, le=1, description="1 jika memakai perangkat baru, 0 jika perangkat lama")
    ip_risk_score: float = Field(0.05, ge=0.0, le=1.0, description="Skor risiko IP (0.0 aman - 1.0 berbahaya)")
    time_since_prev_tx_min: float = Field(180.0, ge=0.0, description="Jeda menit dari transaksi sebelumnya")


class TransactionScoringRequest(BaseModel):
    """Payload JSON yang dikirim sistem kasir/aplikasi saat user menekan tombol Bayar."""
    transaction_id: str = Field(..., examples=["TX-20261223-9981"])
    user_id: str = Field(..., examples=["USR-8821"])
    amount_idr: float = Field(..., gt=0, examples=[6_500_000.0])
    user_historical_avg_idr: float = Field(150_000.0, gt=0, examples=[150_000.0])
    merchant_category: str = Field(..., examples=["crypto_exchange"])
    payment_method: str = Field(..., examples=["ewallet_balance"])
    device_type: str = Field(..., examples=["emulator"])
    tx_velocity_1h: int = Field(0, ge=0, examples=[4])
    distance_from_home_km: float = Field(0.0, ge=0.0, examples=[420.0])
    is_new_device: int = Field(0, ge=0, le=1, examples=[1])
    is_night_tx: int = Field(0, ge=0, le=1, examples=[1])
    ip_risk_score: float = Field(0.05, ge=0.0, le=1.0, examples=[0.84])
    time_since_prev_tx_min: float = Field(120.0, ge=0.0, examples=[1.5])
    failed_pin_attempts: int = Field(0, ge=0, examples=[2])
    recent_history: List[HistoricalStepInput] = Field(
        default_factory=list,
        description="Opsional: maksimal 4 transaksi terakhir user sebelum transaksi ini (untuk Sequence Transformer)",
    )


class RiskFactorExplanation(BaseModel):
    feature: str
    feature_value: float
    shap_log_odds_impact: float
    direction: str


class TransactionScoringResponse(BaseModel):
    transaction_id: str
    decision: str
    hybrid_fraud_probability: float
    ml_gbdt_score: float
    dl_transformer_score: float
    thresholds: Dict[str, float]
    top_risk_explanations: List[RiskFactorExplanation]
    sequence_attention_weights: List[float]
    latency_ms: float


# =============================================================================
# ENDPOINTS REST API
# =============================================================================
@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Endpoint pengecekan kesehatan server oleh Kubernetes / Load Balancer."""
    is_ready = (ARTIFACTS_DIR / "fraud_shield_bundle.pkl").exists()
    return {
        "status": "healthy" if is_ready else "waiting_for_training",
        "model_loaded": bool(_MODEL_REGISTRY),
    }


@app.get("/model-info")
def get_model_info() -> Dict[str, Any]:
    """Menampilkan arsitektur aktif, bobot ensemble, dan metrik evaluasi terakhir."""
    try:
        reg = ensure_models_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    ensemble = reg["ensemble"]
    return {
        "architecture": {
            "machine_learning": "LightGBM + XGBoost Gradient Boosted Decision Trees",
            "deep_learning": "PyTorch Dual-Stream FT-Transformer + Behavioral Sequence Self-Attention",
            "meta_learner": "Calibrated Logistic Regression Stacking",
        },
        "ensemble_relative_weights": {
            "ml_gbdt_share": ensemble.ml_weight_share,
            "dl_transformer_share": ensemble.dl_weight_share,
        },
        "decision_thresholds": {
            "step_up_otp_threshold": ensemble.step_up_threshold,
            "block_threshold": ensemble.block_threshold,
        },
        "test_set_metrics": reg["metrics"],
    }


@app.post("/score-transaction", response_model=TransactionScoringResponse)
def score_transaction(req: TransactionScoringRequest) -> TransactionScoringResponse:
    """
    Menilai risiko penipuan 1 transaksi secara real-time (< 15ms) beserta penjelasan AI.
    """
    start_ns = time.perf_counter_ns()
    try:
        reg = ensure_models_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    preprocessor = reg["preprocessor"]
    ml_model = reg["ml_model"]
    dl_trainer = reg["dl_trainer"]
    ensemble = reg["ensemble"]
    seq_len = DEFAULT_CONFIG.seq_len

    # 1. Hitung fitur rekayasa (Feature Engineering) persis seperti saat training!
    amount_log = float(np.log1p(req.amount_idr))
    amount_ratio = float(np.clip(req.amount_idr / max(req.user_historical_avg_idr, 1_000.0), 0.05, 30.0))
    time_since_log = float(np.log1p(max(req.time_since_prev_tx_min, 0.05)))

    single_df = pd.DataFrame([{
        "merchant_category": req.merchant_category,
        "payment_method": req.payment_method,
        "device_type": req.device_type,
        "amount_log": amount_log,
        "amount_vs_user_avg": amount_ratio,
        "tx_velocity_1h": float(req.tx_velocity_1h),
        "distance_from_home_km": float(req.distance_from_home_km),
        "is_new_device": float(req.is_new_device),
        "is_night_tx": float(req.is_night_tx),
        "ip_risk_score": float(req.ip_risk_score),
        "time_since_prev_tx_min": time_since_log,
        "failed_pin_attempts": float(req.failed_pin_attempts),
    }])

    # 2. Susun jendela urutan (Sequence Window) ukuran (1, seq_len, 6)
    seq_raw = np.zeros((1, seq_len, len(DEFAULT_CONFIG.sequence_feature_cols)), dtype=np.float32)
    hist_vectors: List[List[float]] = []
    for h in req.recent_history[-(seq_len - 1):]:
        hist_vectors.append([
            float(np.log1p(h.amount_idr)),
            float(np.clip(h.amount_vs_user_avg, 0.05, 30.0)),
            float(h.distance_from_home_km),
            float(h.is_new_device),
            float(h.ip_risk_score),
            float(np.log1p(max(h.time_since_prev_tx_min, 0.05))),
        ])
    current_vec = [
        amount_log,
        amount_ratio,
        float(req.distance_from_home_km),
        float(req.is_new_device),
        float(req.ip_risk_score),
        time_since_log,
    ]
    window = hist_vectors + [current_vec]
    pad_offset = seq_len - len(window)
    for idx, vec in enumerate(window):
        seq_raw[0, pad_offset + idx, :] = vec

    # 3. Transformasi fitur dengan preprocessor yang sama dengan fase Training
    X_ml, X_cat, X_num = preprocessor.transform_tabular(single_df)
    X_seq = preprocessor.transform_sequence(seq_raw)

    # 4. Prediksi Machine Learning (LightGBM + XGBoost) + Penjelasan TreeSHAP
    ml_prob = float(ml_model.predict_proba(X_ml)[0])
    shap_reasons = ml_model.explain_single_transaction(X_ml, top_k=4)

    # 5. Prediksi Deep Learning (PyTorch Dual-Stream Transformer) + Sequence Attention
    dl_prob, seq_attn_weights = dl_trainer.predict_single_with_attention(X_cat, X_num, X_seq)

    # 6. Keputusan Hybrid Ensemble
    hybrid_prob = float(
        ensemble.predict_proba(np.array([ml_prob]), np.array([dl_prob]))[0]
    )
    decision = ensemble.decide_action(hybrid_prob)
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

    return TransactionScoringResponse(
        transaction_id=req.transaction_id,
        decision=decision,
        hybrid_fraud_probability=round(hybrid_prob, 4),
        ml_gbdt_score=round(ml_prob, 4),
        dl_transformer_score=round(dl_prob, 4),
        thresholds={
            "step_up_otp": ensemble.step_up_threshold,
            "block": ensemble.block_threshold,
        },
        top_risk_explanations=[RiskFactorExplanation(**r) for r in shap_reasons],
        sequence_attention_weights=seq_attn_weights,
        latency_ms=round(elapsed_ms, 2),
    )
