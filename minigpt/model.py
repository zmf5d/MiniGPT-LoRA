"""MiniGPT：GPT-2 风格的自回归语言模型。

结构: Token Embed + Pos Embed -> [TransformerBlock]*n -> LayerNorm -> Linear
支持 learned 和 rope 两种位置编码模式。
参考: GPT-2 (Radford et al., 2019), nanoGPT (Karpathy)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import TransformerBlock
from .rope import RotaryEmbedding, apply_rotary_pos_emb


class GPTConfig:
    def __init__(self, **kwargs):
        self.vocab_size: int = 50257
        self.max_seq_len: int = 256
        self.d_model: int = 768
        self.n_heads: int = 12
        self.n_layers: int = 12
        self.dropout: float = 0.1
        self.pos_encoding: str = "learned"  # "learned" or "rope"
        self.rope_base: float = 10000.0
        for k, v in kwargs.items():
            setattr(self, k, v)


class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_encoding = config.pos_encoding
        if self.pos_encoding == "learned":
            self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)
        elif self.pos_encoding == "rope":
            self.rope = RotaryEmbedding(config.d_model // config.n_heads,
                                        config.max_seq_len, config.rope_base)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config.d_model, config.n_heads,
                             config.max_seq_len, config.dropout)
            for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('o_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0,
                                      std=0.02/math.sqrt(2*config.n_layers))
        n_params = sum(p.numel() for p in self.parameters())
        print(f"MiniGPT: layers={config.n_layers} d={config.d_model} "
              f"heads={config.n_heads} pos={config.pos_encoding} "
              f"params={n_params/1e6:.1f}M")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None: torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.max_seq_len
        tok_emb = self.token_embed(idx)
        if self.pos_encoding == "learned":
            pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
            x = self.drop(tok_emb + self.pos_embed(pos).unsqueeze(0))
        else:
            x = self.drop(tok_emb)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = (idx if idx.size(1) <= self.config.max_seq_len
                        else idx[:, -self.config.max_seq_len:])
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def small_config(vocab_size=64, max_seq_len=64):
    return GPTConfig(vocab_size=vocab_size, max_seq_len=max_seq_len,
                     d_model=128, n_heads=4, n_layers=4, dropout=0.1)

def medium_config(vocab_size=64, max_seq_len=128):
    return GPTConfig(vocab_size=vocab_size, max_seq_len=max_seq_len,
                     d_model=256, n_heads=8, n_layers=6, dropout=0.1)
