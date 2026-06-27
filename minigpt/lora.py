"""LoRA: Low-Rank Adaptation for Transformer fine-tuning.

论文：Hu et al., ICLR 2022
核心思想：冻结预训练权重 W，将参数更新分解为低秩矩阵 BA，
即 h = Wx + (alpha/r) * BAx。仅 A 和 B 参与训练。

本实现的特点：
- 不依赖任何第三方 adapter 库（纯 PyTorch）
- 支持按模块名称选择性注入
- 支持合并/分离权重（推理零开销）
- 提供参数统计和 checkpoint 保存/加载
"""

import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """LoRA 包装器：包裹任意 nn.Linear 层，注入低秩适配器。

    前向传播计算: out = W @ x + (alpha / r) * B @ A @ x

    其中：
      W: 冻结的预训练权重
      A: (r, in_features) — Kaiming 初始化
      B: (out_features, r) — 零初始化
      alpha: 缩放系数，控制适配器的影响强度
      r: 低秩分解的秩
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0,
                 dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha

        # 冻结原始参数
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        in_f, out_f = base.in_features, base.out_features

        # 低秩矩阵
        self.A = nn.Parameter(torch.zeros(r, in_f))
        self.B = nn.Parameter(torch.zeros(out_f, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # B 保持零初始化，使 adapter 初始等效于恒等映射

        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.dropout(x) @ self.A.T @ self.B.T
        return base_out + self.scaling * lora_out

    def merge_weights(self):
        """将 LoRA 权重合并回基础权重。

        合并后 adapter 矩阵失效，推理行为完全等价于标准 nn.Linear。
        适用于部署场景。
        """
        delta = self.scaling * (self.B @ self.A)
        self.base.weight.data += delta
        self.A.requires_grad = False
        self.B.requires_grad = False

    def unmerge_weights(self):
        """取消合并，恢复原始权重（仅在 merge_weights 后可用）。"""
        delta = self.scaling * (self.B @ self.A)
        self.base.weight.data -= delta


def mark_only_lora_as_trainable(model: nn.Module):
    """遍历模型，仅保留 LoRA 参数和 bias 为可训练状态。

    这确保微调时不会意外更新预训练权重。
    """
    for name, param in model.named_parameters():
        if 'lora_' in name or 'bias' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def inject_lora(model: nn.Module, r: int = 8, alpha: float = 16.0,
                target_modules: tuple = ("q_proj", "v_proj"),
                dropout: float = 0.0) -> nn.Module:
    """在模型的指定线性层中注入 LoRA 适配器。

    默认目标：q_proj 和 v_proj（attention 的 query/value 投影）。
    这是原论文推荐的配置，在参数量和效果之间取得最佳平衡。
    也可扩展至 k_proj、o_proj、fc1、fc2 等。

    参数：
        model: 预训练模型
        r: LoRA 的秩
        alpha: 缩放系数
        target_modules: 需要注入的模块名称后缀元组
        dropout: adapter 的 dropout 率
    返回：
        注入 LoRA 后的模型（原地修改）
    """
    replaced = []
    for name, module in model.named_modules():
        if not any(name.endswith(t) for t in target_modules):
            continue
        if not isinstance(module, nn.Linear):
            continue

        # 通过属性路径定位父模块
        parent = model
        *path, leaf = name.split(".")
        for part in path:
            parent = getattr(parent, part)

        wrapped = LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
        setattr(parent, leaf, wrapped)
        replaced.append(name)

    print(f"Injected LoRA (r={r}) into {len(replaced)} layers: {replaced}")
    mark_only_lora_as_trainable(model)
    return model


def save_lora_weights(model: nn.Module, path: str):
    """仅保存 LoRA 参数（不含冻结的预训练权重）。

    checkpoint 体积小（通常 < 1MB），支持多任务切换：
    只需保存/加载不同的 adapter 权重，基础模型保持不变。
    """
    lora_state = {k: v for k, v in model.state_dict().items()
                  if 'lora_' in k or 'A' in k or 'B' in k}
    torch.save(lora_state, path)
    print(f"Saved {len(lora_state)} LoRA parameters to {path}")


def load_lora_weights(model: nn.Module, path: str):
    """加载 LoRA 权重，仅更新 adapter 参数。"""
    lora_state = torch.load(path, map_location='cpu')
    model_state = model.state_dict()
    for k, v in lora_state.items():
        if k in model_state:
            model_state[k].copy_(v)
    print(f"Loaded LoRA weights from {path}")


def count_parameters(model: nn.Module) -> dict:
    """统计模型中各类参数的数量。

    返回字典包含 total、trainable、frozen 三类计数。
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "ratio": f"{100 * trainable / total:.2f}%"
    }
