"""训练脚本：预训练 MiniGPT + LoRA 微调。

示例：
  python train.py --mode finetune --lora_r 8 --epochs 20
"""

import argparse, time, os, random
import torch
import torch.nn.functional as F
from minigpt.model import MiniGPT, GPTConfig
from minigpt.lora import inject_lora, count_parameters, save_lora_weights
from minigpt.tokenizer import CharTokenizer, load_names_dataset, prepare_training_data


def set_seed(seed=42):
    random.seed(seed); torch.manual_seed(seed)


def get_batch(samples, batch_size, device):
    idxs = random.sample(range(len(samples)), batch_size)
    x = torch.stack([torch.tensor(samples[i][0]) for i in idxs]).to(device)
    y = torch.stack([torch.tensor(samples[i][1]) for i in idxs]).to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model, samples, batch_size, device, eval_iters=50):
    model.eval(); total = 0.0
    for _ in range(eval_iters):
        x, y = get_batch(samples, batch_size, device)
        _, loss = model(x, y); total += loss.item()
    model.train()
    return total / eval_iters


@torch.no_grad()
def sample_names(model, tokenizer, device, prompt="a", count=5):
    model.eval()
    ids = torch.tensor([tokenizer.encode_with_bos(prompt)]).to(device)
    out = model.generate(ids, max_new_tokens=20, temperature=0.8)
    names = [tokenizer.decode(out[i].tolist()) for i in range(min(count, out.shape[0]))]
    model.train()
    return names


def run_pretrain(args):
    device = torch.device(args.device)
    print(f"Pretrain | {args.d_model}d {args.n_layers}L {args.n_heads}H | {args.epochs} epochs")
    names = load_names_dataset()
    tokenizer = CharTokenizer(names)
    samples = prepare_training_data(names[:args.n_train], tokenizer, seq_len=args.seq_len)
    val_samples = prepare_training_data(names[args.n_train:], tokenizer, seq_len=args.seq_len)
    print(f"Train: {len(samples)}, Val: {len(val_samples)}, Vocab: {tokenizer.vocab_size}")

    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, max_seq_len=args.seq_len,
                    d_model=args.d_model, n_heads=args.n_heads,
                    n_layers=args.n_layers, pos_encoding=args.pos)
    model = MiniGPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_val = float('inf')

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train(); total = 0.0
        n_batches = len(samples) // args.batch_size
        for _ in range(n_batches):
            x, y = get_batch(samples, args.batch_size, device)
            opt.zero_grad()
            _, loss = model(x, y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += loss.item()
        val_loss = estimate_loss(model, val_samples, args.batch_size, device)
        print(f"Epoch {epoch:3d} | train: {total/n_batches:.4f} | val: {val_loss:.4f} | {time.time()-t0:.1f}s")
        if val_loss < best_val:
            best_val = val_loss; torch.save(model.state_dict(), args.save_path)
        if epoch % 5 == 0:
            print(f"  Samples: {sample_names(model, tokenizer, device)[:3]}")
    print(f"Best val: {best_val:.4f} -> {args.save_path}")


def run_finetune(args):
    device = torch.device(args.device)
    print(f"LoRA FT | r={args.lora_r} | {args.epochs} epochs")
    names = load_names_dataset()
    tokenizer = CharTokenizer(names)
    samples = prepare_training_data(names[:args.n_train], tokenizer, seq_len=args.seq_len)
    val_samples = prepare_training_data(names[args.n_train:], tokenizer, seq_len=args.seq_len)
    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, max_seq_len=args.seq_len,
                    d_model=args.d_model, n_heads=args.n_heads,
                    n_layers=args.n_layers, pos_encoding=args.pos)
    model = MiniGPT(cfg).to(device)
    if os.path.exists(args.load_path):
        model.load_state_dict(torch.load(args.load_path, map_location=device))
        print(f"Loaded {args.load_path}")
    base_val = estimate_loss(model, val_samples, args.batch_size, device)
    print(f"Base val: {base_val:.4f}  Samples: {sample_names(model, tokenizer, device)[:3]}")
    model = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, target_modules=("q_proj","v_proj"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    best_val = float('inf')
    for epoch in range(1, args.epochs + 1):
        t0 = time.time(); model.train(); total = 0.0
        for _ in range(len(samples) // args.batch_size):
            x, y = get_batch(samples, args.batch_size, device)
            opt.zero_grad(); _, loss = model(x, y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += loss.item()
        val_loss = estimate_loss(model, val_samples, args.batch_size, device)
        n_batches = len(samples) // args.batch_size
        print(f"Epoch {epoch:3d} | loss: {total/n_batches:.4f} | val: {val_loss:.4f} | {time.time()-t0:.1f}s")
        if val_loss < best_val:
            best_val = val_loss; save_lora_weights(model, args.save_path)
        if epoch % 5 == 0:
            print(f"  Samples: {sample_names(model, tokenizer, device)[:3]}")
    print(f"Base: {base_val:.4f} -> LoRA: {best_val:.4f} ({(base_val-best_val)/base_val*100:.1f}% better)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pretrain","finetune"], default="finetune")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--pos", choices=["learned","rope"], default="learned")
    p.add_argument("--seq_len", type=int, default=32)
    p.add_argument("--n_train", type=int, default=20000)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--load_path", default="checkpoints/pretrained.pt")
    p.add_argument("--save_path", default="checkpoints/lora.pt")
    args = p.parse_args()
    set_seed()
    os.makedirs("checkpoints", exist_ok=True)
    if args.mode == "pretrain": run_pretrain(args)
    else: run_finetune(args)
