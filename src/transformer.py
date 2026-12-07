import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import INPUT_DIM, D_MODEL, N_HEADS, D_FF, NUM_LAYERS, DROPOUT


class PositionalEncoding(nn.Module):
    """Encodage positionnel sinusoïdal fixe (Attention Is All You Need)."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        # Enregistré comme buffer (non entraînable, mais sauvegardé avec le modèle)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (batch_size, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    """Implémentation manuelle de la Scaled Dot-Product Attention multi-têtes."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model doit être divisible par n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Projections linéaires Q, K, V et sortie
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        batch_size, seq_len, _ = x.size()

        # 1. Projections et découpage en n_heads : (B, L, d_model) -> (B, n_heads, L, d_k)
        Q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # 2. Scaled Dot-Product Attention : (Q @ K^T) / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)  # (B, n_heads, L, L)
        attn_probs = self.attn_dropout(attn_weights)

        # 3. Pondération des valeurs V et concaténation des têtes
        context = torch.matmul(attn_probs, V)  # (B, n_heads, L, d_k)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        out = self.W_o(context)
        return out, attn_weights


class CustomEncoderBlock(nn.Module):
    """Bloc Encodeur complet : Multi-Head Attention + Add&Norm + FFN + Add&Norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.mha = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # Sous-couche 1 : Self-Attention + Connexion résiduelle + LayerNorm
        attn_out, attn_weights = self.mha(x)
        x = self.norm1(x + self.dropout1(attn_out))

        # Sous-couche 2 : Feed-Forward Network + Connexion résiduelle + LayerNorm
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))
        return x, attn_weights


class TimeSeriesTransformer(nn.Module):
    """Architecture Encoder-Only complète pour la prédiction du RUL."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_ff: int = D_FF,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        pooling: str = "mean"  # "mean" (Global Average Pooling) ou "last" (dernier cycle)
    ):
        super().__init__()
        self.pooling = pooling

        # 1. Projection linéaire des 14 capteurs vers d_model
        self.input_projection = nn.Linear(input_dim, d_model)

        # 2. Encodage positionnel
        self.pos_encoder = PositionalEncoding(d_model=d_model, dropout=dropout)

        # 3. Empilement de N blocs encodeurs
        self.layers = nn.ModuleList([
            CustomEncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # 4. Tête de régression vers le RUL scalaire
        self.regressor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        # x : (B, L, 14) -> (B, L, d_model)
        x = self.input_projection(x)
        x = self.pos_encoder(x)

        attention_maps = []
        for layer in self.layers:
            x, attn_weights = layer(x)
            if return_attention:
                attention_maps.append(attn_weights)

        # Pooling temporel : (B, L, d_model) -> (B, d_model)
        if self.pooling == "last":
            pooled = x[:, -1, :]
        else:
            pooled = x.mean(dim=1)

        rul_pred = self.regressor(pooled).squeeze(-1)  # (B,)

        if return_attention:
            return rul_pred, attention_maps
        return rul_pred