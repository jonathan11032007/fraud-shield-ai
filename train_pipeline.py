"""
================================================================================
SKRIP UTAMA END-TO-END: PELATIHAN, EVALUASI & DEMO NYATA (train_pipeline.py)
================================================================================
Jalankan file ini dengan perintah:
    python3 train_pipeline.py

Apa yang akan dikerjakan secara berurutan oleh skrip ini?
1. Membangun 12.000 transaksi pembayaran digital realistis + Feature Engineering
   anti-kebocoran waktu (Point-in-Time) & membagi berdasarkan urutan waktu.
2. Melatih Model Machine Learning: LightGBM + XGBoost (Gradient Boosting).
3. Melatih Model Deep Learning: PyTorch Dual-Stream FT-Transformer + Sequence.
4. Melatih Hybrid Stacking Ensemble + mencari threshold penghematan Rupiah terbaik.
5. Membandingkan performa ML vs DL vs Hybrid pada Test Set (data masa depan).
6. Menyimpan seluruh model ke `artifacts/` & menjalankan simulasi transaksi live!
================================================================================
"""

from dataclasses import asdict
import time
import numpy as np

from src.config import ARTIFACTS_DIR, DEFAULT_CONFIG
from src.data_pipeline import build_datasets
from src.dl_transformer import EnterpriseDeepTransformerTrainer
from src.ensemble import (
    HybridFraudEnsemble,
    evaluate_predictions,
    save_production_artifacts,
)
from src.ml_gbdt import EnterpriseGBDTModel


def format_idr(amount: float) -> str:
    """Format angka ke mata uang Rupiah yang nyaman dibaca."""
    return f"Rp {amount:,.0f}".replace(",", ".")


def run_training_pipeline() -> None:
    t0 = time.perf_counter()
    cfg = DEFAULT_CONFIG

    print("=" * 80)
    print("🚀 FRAUDSHIELD AI — ENTERPRISE MACHINE LEARNING & DEEP LEARNING PIPELINE")
    print("   Studi Kasus : Real-Time FinTech Risk Engine (gaya Stripe Radar / GoPay)")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # TAHAP 1: DATA PIPELINE & POINT-IN-TIME FEATURE ENGINEERING
    # -------------------------------------------------------------------------
    print("\n[1/5] Membangun dataset transaksi & Point-in-Time Feature Engineering...")
    datasets, preprocessor = build_datasets(cfg)

    fraud_rate_train = datasets.y_train.mean() * 100
    fraud_rate_test = datasets.y_test.mean() * 100
    print(f"      - Train Set (70% awal)     : {len(datasets.train_df):,} transaksi (Fraud: {fraud_rate_train:.2f}%)")
    print(f"      - Val Set   (15% tengah)   : {len(datasets.val_df):,} transaksi")
    print(f"      - Test Set  (15% terbaru)  : {len(datasets.test_df):,} transaksi (Fraud: {fraud_rate_test:.2f}%)")
    print(f"      - Bentuk Tensor Sequence DL: {datasets.X_train_seq.shape} -> (Sampel, {cfg.seq_len} Riwayat, Fitur)")

    # -------------------------------------------------------------------------
    # TAHAP 2: PELATIHAN MACHINE LEARNING (LightGBM + XGBoost)
    # -------------------------------------------------------------------------
    print("\n[2/5] Melatih Machine Learning Tabular (LightGBM + XGBoost)...")
    ml_model = EnterpriseGBDTModel(cfg).fit(
        datasets.X_train_ml,
        datasets.y_train,
        datasets.X_val_ml,
        datasets.y_val,
    )
    val_ml_probs = ml_model.predict_proba(datasets.X_val_ml)
    test_ml_probs = ml_model.predict_proba(datasets.X_test_ml)

    print("      - Top 5 Sinyal Fitur Terpenting menurut LightGBM + XGBoost:")
    imp_df = ml_model.get_global_feature_importance().head(5)
    for _, row in imp_df.iterrows():
        print(f"        * {row['feature']:<24} : {row['combined_importance_pct']:>5.2f}%")

    # -------------------------------------------------------------------------
    # TAHAP 3: PELATIHAN DEEP LEARNING (PyTorch Dual-Stream Transformer)
    # -------------------------------------------------------------------------
    print("\n[3/5] Melatih Deep Learning (PyTorch FT-Transformer + Sequence Self-Attention)...")
    dl_trainer = EnterpriseDeepTransformerTrainer(
        cat_cardinalities=preprocessor.cat_cardinalities,
        n_num_features=len(cfg.numerical_cols),
        n_seq_features=len(cfg.sequence_feature_cols),
        config=cfg,
    ).fit(
        datasets.X_train_cat,
        datasets.X_train_num,
        datasets.X_train_seq,
        datasets.y_train,
        datasets.X_val_cat,
        datasets.X_val_num,
        datasets.X_val_seq,
        datasets.y_val,
    )

    # Tampilkan perkembangan belajar jaringan saraf pada awal, tengah, dan akhir epoch
    hist = dl_trainer.training_history
    checkpoints_to_print = [hist[0], hist[len(hist) // 2], hist[-1]]
    for h in checkpoints_to_print:
        print(
            f"      - Epoch {int(h['epoch']):>2d}/{cfg.dl_epochs} | "
            f"Focal Loss: {h['train_focal_loss']:.5f} | Val PR-AUC: {h['val_pr_auc']:.4f}"
        )

    val_dl_probs = dl_trainer.predict_proba(datasets.X_val_cat, datasets.X_val_num, datasets.X_val_seq)
    test_dl_probs = dl_trainer.predict_proba(datasets.X_test_cat, datasets.X_test_num, datasets.X_test_seq)

    # -------------------------------------------------------------------------
    # TAHAP 4: HYBRID STACKING ENSEMBLE & OPTIMASI THRESHOLD BISNIS
    # -------------------------------------------------------------------------
    print("\n[4/5] Melatih Hybrid Stacking Meta-Learner & Optimasi Penghematan Rupiah...")
    ensemble = HybridFraudEnsemble(cfg).fit_meta_and_thresholds(
        val_ml_probs=val_ml_probs,
        val_dl_probs=val_dl_probs,
        y_val=datasets.y_val,
        val_amounts_idr=datasets.val_df["amount_idr"].values,
    )
    test_hybrid_probs = ensemble.predict_proba(test_ml_probs, test_dl_probs)

    print(
        f"      - Porsi Sinergi Meta-Learner : ML (GBDT) = {ensemble.ml_weight_share * 100:.1f}% | "
        f"DL (Transformer) = {ensemble.dl_weight_share * 100:.1f}%"
    )
    print(
        f"      - Kebijakan Otomatis 3-Level : APPROVE (< {ensemble.step_up_threshold}) | "
        f"STEP_UP_OTP ({ensemble.step_up_threshold} - {ensemble.block_threshold}) | "
        f"BLOCK (>= {ensemble.block_threshold})"
    )

    # -------------------------------------------------------------------------
    # TAHAP 5: EVALUASI HEAD-TO-HEAD DI DATA MASA DEPAN (TEST SET)
    # -------------------------------------------------------------------------
    test_amounts = datasets.test_df["amount_idr"].values
    report_ml = evaluate_predictions("1. Machine Learning (LGBM+XGB)", datasets.y_test, test_ml_probs, test_amounts, 0.50, cfg)
    report_dl = evaluate_predictions("2. Deep Learning (Transformer)", datasets.y_test, test_dl_probs, test_amounts, 0.50, cfg)
    report_hyb = evaluate_predictions(
        "3. HYBRID ENSEMBLE (ML + DL)",
        datasets.y_test,
        test_hybrid_probs,
        test_amounts,
        ensemble.block_threshold,
        cfg,
    )

    print("\n" + "=" * 80)
    print("📊 HASIL EVALUASI AKHIR PADA TEST SET (SIMULASI PRODUKSI MASA DEPAN)")
    print("=" * 80)
    print(f"{'Model':<32} | {'ROC-AUC':>7} | {'PR-AUC':>7} | {'F1':>6} | {'Rupiah Diselamatkan':>20}")
    print("-" * 80)
    for rep in [report_ml, report_dl, report_hyb]:
        print(
            f"{rep.model_name:<32} | {rep.roc_auc:>7.4f} | {rep.pr_auc:>7.4f} | "
            f"{rep.f1:>6.4f} | {format_idr(rep.net_rupiah_saved):>20}"
        )
    print("-" * 80)
    print(
        f"Detail Hybrid Ensemble -> Penipu Tertangkap: {report_hyb.fraud_caught} | "
        f"Penipu Lolos: {report_hyb.fraud_missed} | Salah Blokir (False Alarm): {report_hyb.false_alarms}"
    )

    # Simpan model produksi untuk server FastAPI
    metrics_summary = {
        "ml_only": asdict(report_ml),
        "dl_only": asdict(report_dl),
        "hybrid_ensemble": asdict(report_hyb),
    }
    bundle_path = save_production_artifacts(
        preprocessor=preprocessor,
        ml_model=ml_model,
        dl_trainer=dl_trainer,
        ensemble=ensemble,
        metrics_summary=metrics_summary,
        artifacts_dir=ARTIFACTS_DIR,
    )
    elapsed = time.perf_counter() - t0
    print(f"\n[5/5] Artefak produksi berhasil disimpan ke: {bundle_path}")
    print(f"✅ Seluruh pipeline selesai dalam {elapsed:.1f} detik! Siap melayani REST API FastAPI.")


if __name__ == "__main__":
    run_training_pipeline()
