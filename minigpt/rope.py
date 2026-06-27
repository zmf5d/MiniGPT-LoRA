"""RoPE (Rotary Position Embedding) 位置编码。

论文：Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding"
RoPE 通过旋转变换将位置信息注入 attention 的 query 和 key 向量，
使 attention score 仅依赖于 token 之间的相对位置。

这是本项目的改进点之一：将原 GPT-2 的可学习位置编码替换为 RoPE。
"""

import math
import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """旋转位置嵌入（RoPE）。

    对 query 和 key 向量的每对相邻维度进行二维旋转，
    旋转角度由位置索引决定，频率呈几何级数递减。

    参数：
        dim: 每个注意力头的维度（必须是偶数）
        max_seq_len: 最大序列长度
        base: 频率基数（默认 10000，与原始论文一致）
    """

    def __init__(self, dim: int, max_seq_len: int = 512, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "RoPE dimension must be even"
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # 预计算频率: 1 / (base^(2i/d)) for i = 0, 1, ..., dim/2-1
        freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("freq", freq)  # (dim/2,)

        # 预计算所有位置的旋转角: (max_seq_len, dim/2)
        position = torch.arange(max_seq_len).float().unsqueeze(1)
        angles = position * freq.unsqueeze(0)  # (max_seq_len, dim/2)
        self.register_buffer("cos", torch.cos(angles))  # (max_seq_len, dim/2)
        self.register_buffer("sin", torch.sin(angles))

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """对输入张量施加旋转位置编码。

        参数：
            x: shape (batch, seq_len, dim)
            offset: 用于KV缓存的起始位置偏移
        返回：
            与输入同形状的旋转后张量
        """
        seq_len = x.shape[1]
        # 取出当前位置的 cos 和 sin 值
        cos = self.cos[offset:offset + seq_len].unsqueeze(0)  # (1, seq_len, dim/2)
        sin = self.sin[offset:offset + seq_len].unsqueeze(0)

        # 将 x 重组为复数形式：(x0, x1, x2, x3, ...) ->  (x0 + i*x1, x2 + i*x3, ...)
        x_reshape = x.float().reshape(*x.shape[:-1], -1, 2)
        x_complex = torch.view_as_complex(x_reshape)

        # 旋转复数: z * e^(iθ) = z * (cos θ + i sin θ)
        rot = torch.view_as_complex(
            torch.stack([cos, sin], dim=-1))  # (1, seq_len, dim/2)
        x_rotated = x_complex * rot

        # 转回实数形式
        x_out = torch.view_as_real(x_rotated).flatten(-2)
        return x_out.type_as(x)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor,
                         rope: RotaryEmbedding, offset: int = 0):
    """对 attention 的 query 和 key 分别施加 RoPE。

    这是将 RoPE 集成到标准 attention 计算的便捷函数。
    仅在 query 和 key 上施加旋转，不在 value 上施加。

    参数：
        q: query 张量 (batch, n_heads, seq_len, head_dim)
        k: key 张量 (batch, n_heads, seq_len, head_dim)
        rope: RotaryEmbedding 实例
        offset: KV 缓存偏移
    返回：
        (q_rotated, k_rotated)
    """
    # 将多头维度合并到 batch 维度进行批量操作
    B, H, T, D = q.shape
    q_flat = q.transpose(1, 2).reshape(B * T, H, D)
    k_flat = k.transpose(1, 2).reshape(B * T, H, D)

    # RoPE 应用到每个头
    q_rope = []
    k_rope = []
    for h in range(H):
        q_h = rope(q_flat[:, h:h+1, :], offset)
        k_h = rope(k_flat[:, h:h+1, :], offset)
        q_rope.append(q_h)
        k_rope.append(k_h)

    q_out = torch.cat(q_rope, dim=1).reshape(B, T, H, D).transpose(1, 2)
    k_out = torch.cat(k_rope, dim=1).reshape(B, T, H, D).transpose(1, 2)
    return q_out, k_out


# ── 对比实验工具 ──────────────────────────────────────────────────

def compare_position_encodings():
    """打印 RoPE 与可学习位置编码的主要区别（用于实验报告）。"""
    comparison = """
    ┌──────────────────┬─────────────────────┬─────────────────────┐
    │ 特性             │ 可学习位置编码      │ RoPE                │
    ├──────────────────┼─────────────────────┼─────────────────────┤
    │ 参数来源         │ 随机初始化 + 训练   │ 确定性数学公式      │
    │ 是否可学习       │ 是                  │ 否                  │
    │ 外推能力         │ 差（固定长度）      │ 较好（相对位置）    │
    │ 相对位置感知     │ 隐式（需要学习）    │ 显式（旋转角度差）  │
    │ 参数量           │ max_len × d_model   │ 0                   │
    │ 长序列泛化       │ 受限                │ 天然支持            │
    └──────────────────┴─────────────────────┴─────────────────────┘
    """
    print(comparison)
    return comparison
