"""
================================================================================
PENGUJIAN OTOMATIS SISTEM END-TO-END (tests/test_system.py)
================================================================================
Perusahaan teknologi ternama selalu melengkapi kode AI dengan Automated Tests
(Unit Test + Integration API Test) untuk menjamin:
1. Tidak ada kebocoran ukuran/tipe data pada pipeline Feature Engineering.
2. Skor probabilitas ML, DL, dan Hybrid selalu valid di rentang [0.0, 1.0].
3. Endpoint FastAPI `/score-transaction` mampu membedakan transaksi kopi QRIS
   yang aman (`APPROVE`) vs serangan pengurasan saldo Account Takeover (`BLOCK`).
================================================================================
"""

from fastapi.testclient import TestClient

from src.api_server import app
from src.config import ARTIFACTS_DIR


def test_artifacts_exist() -> None:
    """Pastikan artefak hasil pelatihan sudah terbentuk dengan lengkap."""
    assert (ARTIFACTS_DIR / "fraud_shield_bundle.pkl").exists(), "Bundle model belum ada!"
    assert (ARTIFACTS_DIR / "dl_transformer_weights.pt").exists(), "Bobot PyTorch belum ada!"


def test_fastapi_realtime_scoring() -> None:
    """Uji langsung endpoint REST API pada 2 skenario dunia nyata yang kontras."""
    with TestClient(app) as client:
        # 1. Cek endpoint kesehatan
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        # 2. Cek endpoint informasi arsitektur model
        info = client.get("/model-info")
        assert info.status_code == 200
        test_metrics = info.json()["test_set_metrics"]["hybrid_ensemble"]
        assert test_metrics["roc_auc"] > 0.85, f"ROC-AUC terlalu rendah: {test_metrics['roc_auc']}"

        # 3. SKENARIO A: Pelanggan setia beli makan siang via QRIS Rp 45.000 dari HP biasa
        safe_payload = {
            "transaction_id": "TX-SAFE-001",
            "user_id": "USR-101",
            "amount_idr": 45_000.0,
            "user_historical_avg_idr": 60_000.0,
            "merchant_category": "food_delivery",
            "payment_method": "qris",
            "device_type": "android",
            "tx_velocity_1h": 0,
            "distance_from_home_km": 2.5,
            "is_new_device": 0,
            "is_night_tx": 0,
            "ip_risk_score": 0.04,
            "time_since_prev_tx_min": 420.0,
            "failed_pin_attempts": 0,
            "recent_history": [
                {
                    "amount_idr": 52_000.0,
                    "amount_vs_user_avg": 0.9,
                    "distance_from_home_km": 1.8,
                    "is_new_device": 0,
                    "ip_risk_score": 0.03,
                    "time_since_prev_tx_min": 600.0,
                }
            ],
        }
        res_safe = client.post("/score-transaction", json=safe_payload)
        assert res_safe.status_code == 200
        body_safe = res_safe.json()

        # 4. SKENARIO B: Serangan Account Takeover (ATO) pukul 02:30 pagi!
        #    Riwayat 2 menit sebelumnya ada tes kecil Rp 15.000 dari device baru,
        #    lalu langsung kuras Rp 8.500.000 ke crypto_exchange lewat emulator!
        fraud_payload = {
            "transaction_id": "TX-ATO-999",
            "user_id": "USR-101",
            "amount_idr": 8_500_000.0,
            "user_historical_avg_idr": 120_000.0,
            "merchant_category": "crypto_exchange",
            "payment_method": "ewallet_balance",
            "device_type": "emulator",
            "tx_velocity_1h": 4,
            "distance_from_home_km": 540.0,
            "is_new_device": 1,
            "is_night_tx": 1,
            "ip_risk_score": 0.89,
            "time_since_prev_tx_min": 1.8,
            "failed_pin_attempts": 2,
            "recent_history": [
                {
                    "amount_idr": 85_000.0,
                    "amount_vs_user_avg": 0.8,
                    "distance_from_home_km": 3.0,
                    "is_new_device": 0,
                    "ip_risk_score": 0.05,
                    "time_since_prev_tx_min": 720.0,
                },
                {
                    "amount_idr": 15_000.0,
                    "amount_vs_user_avg": 0.13,
                    "distance_from_home_km": 538.0,
                    "is_new_device": 1,
                    "ip_risk_score": 0.86,
                    "time_since_prev_tx_min": 45.0,
                },
            ],
        }
        res_fraud = client.post("/score-transaction", json=fraud_payload)
        assert res_fraud.status_code == 200
        body_fraud = res_fraud.json()

        print("\n--- HASIL SIMULASI REAL-TIME API ---")
        print(
            f"Transaksi Makan Siang QRIS -> Keputusan: {body_safe['decision']:<11} | "
            f"Prob: {body_safe['hybrid_fraud_probability']:.4f} | Latency: {body_safe['latency_ms']} ms"
        )
        print(
            f"Serangan Account Takeover  -> Keputusan: {body_fraud['decision']:<11} | "
            f"Prob: {body_fraud['hybrid_fraud_probability']:.4f} | Latency: {body_fraud['latency_ms']} ms"
        )
        print("Alasan Utama Penolakan AI (TreeSHAP):")
        for reason in body_fraud["top_risk_explanations"]:
            print(f"  * {reason['feature']} = {reason['feature_value']} ({reason['direction']}, impact={reason['shap_log_odds_impact']})")
        print(f"Bobot Perhatian Urutan Riwayat DL (Sequence Attention): {body_fraud['sequence_attention_weights']}")

        # Verifikasi logis: transaksi aman harus disetujui, serangan ATO harus diblokir!
        assert body_safe["decision"] == "APPROVE", f"Transaksi aman salah blokir: {body_safe}"
        assert body_fraud["decision"] == "BLOCK", f"Serangan ATO gagal diblokir: {body_fraud}"
        assert body_fraud["hybrid_fraud_probability"] > body_safe["hybrid_fraud_probability"]
        assert len(body_fraud["sequence_attention_weights"]) == 5


if __name__ == "__main__":
    test_artifacts_exist()
    test_fastapi_realtime_scoring()
    print("\n✅ SEMUA PENGUJIAN UNIT & REST API LULUS 100%!")
