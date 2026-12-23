"""
================================================================================
MODUL 4: DEEP LEARNING MODERN — PYTORCH DUAL-STREAM TRANSFORMER (dl_transformer.py)
================================================================================
Mengapa perusahaan seperti Stripe, PayPal, Alibaba, dan Grab menambahkan
Deep Learning berbasis Transformer di samping XGBoost/LightGBM?

Karena pohon keputusan (GBDT) hanya melihat "potret sesaat" (1 baris tabel),
sedangkan Deep Learning Transformer memiliki 2 kemampuan super:
1. FT-Transformer (Feature Tokenizer + Self-Attention):
   Mengubah setiap kolom tabel menjadi "kata" (vektor Embedding), lalu memakai
   mekanisme Self-Attention (teknologi inti di balik ChatGPT/BERT) agar setiap
   fitur bisa "saling berdiskusi" menemukan kombinasi mencurigakan.
2. Behavioral Sequence Attention (Memori Urutan Perilaku):
   Membaca urutan 5 transaksi terakhir user secara berurutan. Jika transaksi ke-4
   adalah "tes kecil Rp12.000 dari HP baru" dan transaksi ke-5 adalah "beli aset
   kripto Rp8.000.000 dua menit kemudian", Transformer langsung menangkap pola
   Account Takeover tersebut!

Teknik Deep Learning Terkini yang Dipakai di File Ini:
- Multi-Head Self-Attention + Pre-LayerNorm + GELU + Residual Connections
- Binary Focal Loss (ciptaan peneliti Meta AI untuk data sangat timpang/imbalanced)
- AdamW Optimizer + CosineAnnealingLR + Gradient Clipping (standar training LLM/ViT)
================================================================================
"""

import copy
from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.config import DEFAULT_CONFIG, FraudSystemConfig


class BinaryFocalLossWithLogits(nn.Module):
    """
    FOCAL LOSS — Rahasia Deep Learning Menghadapi Data Timpang (Imbalanced Data).

    Masalah Cross-Entropy biasa:
    Jika 95% transaksi aman dan hanya 5% penipuan, jaringan saraf akan kebanjiran
    sinyal dari ribuan transaksi aman yang mudah ditebak.

    Solusi Focal Loss:
    Mengalikan error dengan faktor `(1 - p_t)^gamma`.
    - Jika transaksi aman sudah mudah ditebak (probabilitas benar `p_t` = 0.99),
      faktor `(1 - 0.99)^2 = 0.0001` -> error-nya hampir diabaikan!
    - Jika ada penipu licik yang sulit ditebak (`p_t` = 0.20),
      faktor `(1 - 0.20)^2 = 0.64` -> jaringan saraf dipaksa FOKUS belajar kasus ini!
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Hitung Binary Cross Entropy standar tanpa dirata-rata dulu
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)

        # p_t adalah seberapa yakin model terhadap jawaban yang BENAR
        p_t = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)

        focal_weight = alpha_t * ((1.0 - p_t) ** self.gamma)
        return (focal_weight * bce_loss).mean()


class NumericalFeatureTokenizer(nn.Module):
    """
    Mengubah setiap angka tunggal (misal `ip_risk_score = 0.82`) menjadi sebuah
    vektor kaya makna berukuran `embed_dim` (misal 32 angka).

    Rumus sederhana untuk fitur numerik ke-j:
        Token_j = (nilai_fitur_j * Bobot_j) + Bias_j

    Analogi:
    Jika di NLP (ChatGPT) setiap KATA diubah menjadi vektor 32 dimensi,
    maka di FT-Transformer setiap KOLOM TABEL diubah menjadi vektor 32 dimensi!
    """

    def __init__(self, n_num_features: int, embed_dim: int):
        super().__init__()
        # Parameter bobot & bias terpisah untuk masing-masing kolom numerik
        self.weight = nn.Parameter(torch.randn(1, n_num_features, embed_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(1, n_num_features, embed_dim))

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # Input x_num : (Batch, N_Num) -> diperluas jadi (Batch, N_Num, 1)
        # Output      : (Batch, N_Num, Embed_Dim)
        return x_num.unsqueeze(-1) * self.weight + self.bias


class FraudBehavioralTransformer(nn.Module):
    """
    Arsitektur Jaringan Saraf Tiruan (Neural Network) Dual-Stream:
      [Aliran 1: FT-Transformer Tabular]  +  [Aliran 2: Sequence History Attention]
                                    \\            /
                              [Fusion MLP Classifier Head]
                                          |
                                 Logit Risiko Penipuan
    """

    def __init__(
        self,
        cat_cardinalities: List[int],
        n_num_features: int,
        n_seq_features: int,
        seq_len: int,
        embed_dim: int = 32,
        num_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.embed_dim = embed_dim

        # ---------------------------------------------------------------------
        # ALIRAN 1: KOMPONEN FT-TRANSFORMER (UNTUK FITUR TRANSAKSI SAAT INI)
        # ---------------------------------------------------------------------
        # Kamus vektor (Embedding) untuk tiap kolom kategori (merchant, payment, device)
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=cardinality, embedding_dim=embed_dim)
            for cardinality in cat_cardinalities
        ])
        # Pengubah angka numerik menjadi token vektor
        self.num_tokenizer = NumericalFeatureTokenizer(n_num_features, embed_dim)

        # Token khusus [CLS] (Classification Token) di posisi depan, bertugas mengumpulkan
        # kesimpulan dari seluruh kolom fitur setelah melewati Self-Attention.
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        tabular_encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",   # GELU: fungsi aktivasi halus standar GPT & BERT modern
            batch_first=True,    # Urutan dimensi intuitif: (Batch, Tokens, Embed_Dim)
            norm_first=True,     # Pre-LayerNorm: membuat pelatihan Transformer jauh lebih stabil!
        )
        self.tabular_transformer = nn.TransformerEncoder(
            tabular_encoder_layer,
            num_layers=2,
            enable_nested_tensor=False,
        )

        # ---------------------------------------------------------------------
        # ALIRAN 2: KOMPONEN BEHAVIORAL SEQUENCE TRANSFORMER (RIWAYAT USER)
        # ---------------------------------------------------------------------
        # Proyeksi fitur tiap transaksi masa lalu ke ukuran `embed_dim`
        self.seq_input_proj = nn.Linear(n_seq_features, embed_dim)

        # Positional Embedding: Memberi "label urutan waktu" ke tiap langkah
        # (agar AI tahu bedanya transaksi 4 langkah lalu vs transaksi terbaru saat ini)
        self.seq_pos_embedding = nn.Parameter(torch.randn(1, seq_len, embed_dim) * 0.02)

        # Multi-Head Self-Attention eksplisit agar kita juga bisa mengambil bobot perhatian
        # (Attention Weights) untuk dijelaskan ke manusia (Explainable Deep Learning!)
        self.seq_attn_norm = nn.LayerNorm(embed_dim)
        self.seq_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.seq_ffn = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )

        # ---------------------------------------------------------------------
        # KEPALA KEPUTUSAN AKHIR (FUSION CLASSIFIER HEAD)
        # Menggabungkan kesimpulan Tabular [CLS] + kesimpulan Urutan Riwayat
        # ---------------------------------------------------------------------
        self.classifier_head = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1),  # Output 1 angka logit (belum di-sigmoid)
        )

    def forward(
        self,
        x_cat: torch.Tensor,
        x_num: torch.Tensor,
        x_seq: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x_cat.size(0)

        # --- LANGKAH 1: Proses Aliran Tabular (FT-Transformer) ---
        # Ubah tiap kolom kategori jadi vektor (Batch, 1, Embed_Dim)
        cat_tokens = [
            emb(x_cat[:, i]).unsqueeze(1)
            for i, emb in enumerate(self.cat_embeddings)
        ]
        # Ubah seluruh kolom numerik jadi vektor (Batch, N_Num, Embed_Dim)
        num_tokens = self.num_tokenizer(x_num)

        # Gandakan token [CLS] sebanyak jumlah transaksi di dalam Batch
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        # Satukan semua token: [CLS] + Kategori + Numerik -> (Batch, 1 + N_Cat + N_Num, Embed_Dim)
        all_tab_tokens = torch.cat([cls_tokens] + cat_tokens + [num_tokens], dim=1)

        # Biarkan seluruh fitur "berdiskusi" melalui Transformer Self-Attention
        tab_encoded = self.tabular_transformer(all_tab_tokens)
        # Ambil ringkasan akhir dari posisi token ke-0 yaitu token [CLS] -> (Batch, Embed_Dim)
        cls_summary = tab_encoded[:, 0, :]

        # --- LANGKAH 2: Proses Aliran Urutan Riwayat (Behavioral Sequence) ---
        # Proyeksikan urutan transaksi & tambahkan penanda posisi waktu
        seq_h = self.seq_input_proj(x_seq) + self.seq_pos_embedding  # (Batch, Seq_Len, Embed_Dim)

        # Self-Attention dengan Residual Connection (x + Attention(Norm(x)))
        seq_normed = self.seq_attn_norm(seq_h)
        attn_out, attn_weights = self.seq_attention(
            seq_normed,
            seq_normed,
            seq_normed,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        seq_h = seq_h + attn_out
        seq_h = seq_h + self.seq_ffn(seq_h)

        # Ambil representasi langkah terakhir (transaksi terkini yang sudah diperkaya konteks masa lalu)
        seq_summary = seq_h[:, -1, :]  # (Batch, Embed_Dim)

        # --- LANGKAH 3: Gabungkan Kedua Aliran & Buat Keputusan ---
        fused = torch.cat([cls_summary, seq_summary], dim=-1)  # (Batch, Embed_Dim * 2)
        logits = self.classifier_head(fused).squeeze(-1)       # (Batch,)

        if return_attention:
            # attn_weights[:, -1, :] menunjukkan seberapa besar transaksi saat ini
            # menaruh curiga/perhatian pada masing-masing transaksi masa lalu!
            return logits, attn_weights[:, -1, :]
        return logits


class EnterpriseDeepTransformerTrainer:
    """
    Manajer pelatihan & prediksi PyTorch yang rapi, deterministik, dan mudah dipakai
    layaknya scikit-learn (`.fit()` dan `.predict_proba()`).
    """

    def __init__(
        self,
        cat_cardinalities: List[int],
        n_num_features: int,
        n_seq_features: int,
        config: FraudSystemConfig = DEFAULT_CONFIG,
    ):
        self.config = config
        self.cat_cardinalities = cat_cardinalities
        self.n_num_features = n_num_features
        self.n_seq_features = n_seq_features
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Kunci seed PyTorch agar bobot awal jaringan saraf konsisten saat belajar
        torch.manual_seed(config.random_seed)

        self.model = FraudBehavioralTransformer(
            cat_cardinalities=cat_cardinalities,
            n_num_features=n_num_features,
            n_seq_features=n_seq_features,
            seq_len=config.seq_len,
            embed_dim=config.dl_embed_dim,
            num_heads=config.dl_num_heads,
            dropout=config.dl_dropout,
        ).to(self.device)

        self.training_history: List[Dict[str, float]] = []

    def fit(
        self,
        X_train_cat: np.ndarray,
        X_train_num: np.ndarray,
        X_train_seq: np.ndarray,
        y_train: np.ndarray,
        X_val_cat: np.ndarray,
        X_val_num: np.ndarray,
        X_val_seq: np.ndarray,
        y_val: np.ndarray,
    ) -> "EnterpriseDeepTransformerTrainer":
        """
        Siklus pelatihan Deep Learning modern:
        Mini-batch DataLoader -> Forward Pass -> Focal Loss -> Backpropagation ->
        Gradient Clipping -> AdamW Step -> Cosine LR Decay -> Simpan Model Terbaik.
        """
        train_ds = TensorDataset(
            torch.from_numpy(X_train_cat),
            torch.from_numpy(X_train_num),
            torch.from_numpy(X_train_seq),
            torch.from_numpy(y_train.astype(np.float32)),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.dl_batch_size,
            shuffle=True,
        )

        criterion = BinaryFocalLossWithLogits(alpha=0.75, gamma=2.0)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.dl_learning_rate,
            weight_decay=1e-4,  # Mencegah bobot neuron tumbuh terlalu ekstrem
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.dl_epochs,
            eta_min=1e-5,
        )

        best_val_pr_auc = -1.0
        best_weights = copy.deepcopy(self.model.state_dict())

        for epoch in range(1, self.config.dl_epochs + 1):
            self.model.train()
            running_loss = 0.0
            n_batches = 0

            for b_cat, b_num, b_seq, b_y in train_loader:
                b_cat = b_cat.to(self.device)
                b_num = b_num.to(self.device)
                b_seq = b_seq.to(self.device)
                b_y = b_y.to(self.device)

                # 1. Bersihkan sisa gradien dari langkah sebelumnya
                optimizer.zero_grad()

                # 2. Forward Pass: prediksi skor logit dari Transformer
                logits = self.model(b_cat, b_num, b_seq)

                # 3. Hitung seberapa meleset tebakan model memakai Focal Loss
                loss = criterion(logits, b_y)

                # 4. Backward Pass (Backpropagation): hitung arah perbaikan tiap neuron
                loss.backward()

                # 5. Gradient Clipping: rem pengaman agar gradien tidak "meledak"
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                # 6. Perbarui bobot jaringan saraf
                optimizer.step()

                running_loss += float(loss.item())
                n_batches += 1

            scheduler.step()

            # Evaluasi pada Validation Set di akhir tiap Epoch
            val_probs = self.predict_proba(X_val_cat, X_val_num, X_val_seq)
            val_pr_auc = float(average_precision_score(y_val, val_probs))
            avg_loss = running_loss / max(n_batches, 1)

            self.training_history.append({
                "epoch": float(epoch),
                "train_focal_loss": round(avg_loss, 5),
                "val_pr_auc": round(val_pr_auc, 4),
            })

            # Simpan snapshot bobot terbaik (Model Checkpointing)
            if val_pr_auc > best_val_pr_auc:
                best_val_pr_auc = val_pr_auc
                best_weights = copy.deepcopy(self.model.state_dict())

        # Pulihkan bobot terbaik sebelum keluar dari fungsi .fit()
        self.model.load_state_dict(best_weights)
        self.model.eval()
        return self

    @torch.no_grad()
    def predict_proba(
        self,
        X_cat: np.ndarray,
        X_num: np.ndarray,
        X_seq: np.ndarray,
    ) -> np.ndarray:
        """
        Menghasilkan probabilitas penipuan (0.0 s.d. 1.0) tanpa menghitung gradien
        (`@torch.no_grad()` membuat inferensi jauh lebih hemat memori & super cepat!).
        """
        self.model.eval()
        ds = TensorDataset(
            torch.from_numpy(X_cat),
            torch.from_numpy(X_num),
            torch.from_numpy(X_seq),
        )
        loader = DataLoader(ds, batch_size=512, shuffle=False)
        probs_list = []

        for b_cat, b_num, b_seq in loader:
            logits = self.model(
                b_cat.to(self.device),
                b_num.to(self.device),
                b_seq.to(self.device),
            )
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_list.append(probs)

        return np.concatenate(probs_list, axis=0).astype(np.float32)

    @torch.no_grad()
    def predict_single_with_attention(
        self,
        X_cat_single: np.ndarray,
        X_num_single: np.ndarray,
        X_seq_single: np.ndarray,
    ) -> Tuple[float, List[float]]:
        """
        Digunakan oleh REST API produksi untuk satu transaksi real-time:
        Mengembalikan probabilitas fraud SEKALIGUS bobot perhatian (Attention Weights)
        pada 5 langkah urutan transaksi terakhir user!
        """
        self.model.eval()
        t_cat = torch.from_numpy(X_cat_single).to(self.device)
        t_num = torch.from_numpy(X_num_single).to(self.device)
        t_seq = torch.from_numpy(X_seq_single).to(self.device)

        logits, seq_attn = self.model(t_cat, t_num, t_seq, return_attention=True)
        prob = float(torch.sigmoid(logits[0]).cpu().item())
        attn_list = [round(float(w), 4) for w in seq_attn[0].cpu().numpy().tolist()]
        return prob, attn_list
