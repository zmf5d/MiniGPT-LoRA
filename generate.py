"""推理脚本：加载训练好的 MiniGPT 模型并生成文本。

示例：
  python generate.py --prompt "jo" --count 10 --temperature 0.8
"""

import argparse, os, torch
from minigpt.model import MiniGPT, GPTConfig
from minigpt.lora import inject_lora, load_lora_weights
from minigpt.tokenizer import CharTokenizer


def run(args):
    device = torch.device(args.device)
    print(f"Device: {device}")

    # 构建词表
    names = ["placeholder"]  # 最小词表，实际从 checkpoint 读取配置
    tokenizer = CharTokenizer(names)

    # 加载模型（假设 vocab_size 已知或来自配置）
    # 这里使用默认配置，实际使用时需匹配训练配置
    cfg = GPTConfig(
        vocab_size=args.vocab_size,
        max_seq_len=args.seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        pos_encoding=args.pos
    )
    model = MiniGPT(cfg).to(device)

    if os.path.exists(args.checkpoint):
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"Checkpoint not found: {args.checkpoint}, using random weights")

    # 如有 LoRA 权重则加载
    if args.lora_path and os.path.exists(args.lora_path):
        model = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha)
        load_lora_weights(model, args.lora_path)
        print(f"Loaded LoRA: {args.lora_path}")

    model.eval()

    # 生成
    prompt = args.prompt
    input_ids = torch.tensor([tokenizer.encode_with_bos(prompt)]).to(device)
    print(f"\nPrompt: '{prompt}'")
    print(f"Temperature: {args.temperature}, Top-k: {args.top_k}")
    print(f"Generating {args.count} samples...\n")

    for i in range(args.count):
        out = model.generate(
            input_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k
        )
        text = tokenizer.decode(out[0].tolist())
        print(f"  [{i+1}] {text}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/pretrained.pt")
    p.add_argument("--lora_path", default="checkpoints/lora.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--vocab_size", type=int, default=27)
    p.add_argument("--seq_len", type=int, default=32)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--pos", default="learned")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--prompt", default="a")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--max_tokens", type=int, default=30)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=None)
    run(p.parse_args())
