"""多头因果自注意力（Multi-Head Causal Self-Attention）。

实现标准Transformer中的缩放点积注意力，带因果掩码。
输入形状为 (batch, seq_len, d_model)，输出同形。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """多头因果自注意力层。

    参数：
        d_model: 模型隐藏维度
        n_heads: 注意力头数（需整除 d_model）
        max_len: 最大序列长度（用于预计算因果掩码）
        dropout: attention dropout 概率
    """

    def __init__(self, d_model: int, n_heads: int, max_len: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        # 预计算因果掩码（下三角矩阵）
        mask = torch.tril(torch.ones(max_len, max_len)).view(
            1, 1, max_len, max_len)
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, seq_len, d_model

        # 投影并拆分为多头: (B, T, C) -> (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 缩放点积注意力
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) * scale            # (B, H, T, T)
        attn = attn.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 加权求和并合并多头
        y = attn @ v                                         # (B, H, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)    # (B, T, C)
        return self.o_proj(y)


class MLP(nn.Module):
    """Transformer 前馈网络，使用 GELU 激活。

    FFN(x) = W2 @ GELU(W1 @ x + b1) + b2
    隐藏维度默认扩展为 d_model 的 4 倍。
    """

    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        hidden_dim = d_model * expansion
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """单个 Transformer 解码器块。

    结构：LayerNorm -> Attention (残差) -> LayerNorm -> MLP (残差)
    使用 pre-norm 架构（与 GPT-2 一致）。
    """

    def __init__(self, d_model: int, n_heads: int, max_len: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # 注意力子层（含残差）
        x = x + self.mlp(self.ln2(x))    # FFN 子层（含残差）
        return x
