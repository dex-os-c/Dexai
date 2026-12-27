import argparse
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path

CHECKPOINT_MAGIC = b"DEXGPT01"


@dataclass
class DexConfig:
    vocab_size: int = 256
    max_seq_len: int = 256
    n_layers: int = 8
    n_heads: int = 8
    d_model: int = 320
    d_ff: int = 1280

    def param_count(self) -> int:
        d = self.d_model
        per_layer = 4 * d + 3 * d * d + d * d + 2 * self.d_ff * d
        return self.vocab_size * d + self.max_seq_len * d + self.n_layers * per_layer + 2 * d

    def validate(self) -> None:
        assert 1 <= self.vocab_size <= 256
        assert self.max_seq_len > 0 and self.n_layers > 0 and self.n_heads > 0
        assert self.d_model > 0 and self.d_model % self.n_heads == 0
        assert self.d_ff > 0


PRESETS = {
    "tiny": DexConfig(256, 128, 4, 4, 128, 512),
    "1m": DexConfig(256, 256, 5, 4, 128, 512),
    "10m": DexConfig(256, 256, 8, 8, 320, 1280),
    "30m": DexConfig(256, 512, 10, 8, 512, 2048),
    "125m": DexConfig(256, 1024, 18, 12, 768, 3072),
    "300m": DexConfig(256, 1024, 24, 16, 1024, 4096),
    "350m": DexConfig(256, 1024, 24, 16, 1024, 4096),
    "1b": DexConfig(256, 1024, 24, 16, 2048, 8192),
}


def build_config(args: argparse.Namespace) -> DexConfig:
    base = PRESETS[args.preset.lower()]
    d_model = args.d_model if args.d_model is not None else base.d_model
    d_ff = args.d_ff if args.d_ff is not None else (d_model * 4 if args.d_model is not None else base.d_ff)
    cfg = DexConfig(
        vocab_size=args.vocab if args.vocab is not None else base.vocab_size,
        max_seq_len=args.max_seq if args.max_seq is not None else base.max_seq_len,
        n_layers=args.layers if args.layers is not None else base.n_layers,
        n_heads=args.heads if args.heads is not None else base.n_heads,
        d_model=d_model,
        d_ff=d_ff,
    )
    cfg.validate()
    return cfg


def cosine_lr(step: int, total_steps: int, warmup: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * ((step + 1) / max(1, warmup))
    if step >= total_steps:
        return min_lr
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_torch_model(cfg: DexConfig):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DexBlock(nn.Module):
        def __init__(self, c: DexConfig):
            super().__init__()
            self.n_heads = c.n_heads
            self.head_dim = c.d_model // c.n_heads
            self.ln1 = nn.LayerNorm(c.d_model, eps=1e-5)
            self.wqkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
            self.wo = nn.Linear(c.d_model, c.d_model, bias=False)
            self.ln2 = nn.LayerNorm(c.d_model, eps=1e-5)
            self.w1 = nn.Linear(c.d_model, c.d_ff, bias=False)
            self.w2 = nn.Linear(c.d_ff, c.d_model, bias=False)

        def forward(self, x):
            b, t, d = x.shape
            qkv = self.wqkv(self.ln1(x))
            q, k, v = qkv.split(d, dim=-1)
            q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).contiguous().view(b, t, d)
            x = x + self.wo(y)
            h = F.gelu(self.w1(self.ln2(x)), approximate="tanh")
            x = x + self.w2(h)
            return x

    class DexNet(nn.Module):
        def __init__(self, c: DexConfig):
            super().__init__()
            self.cfg = c
            self.wte = nn.Embedding(c.vocab_size, c.d_model)
            self.wpe = nn.Embedding(c.max_seq_len, c.d_model)
            self.blocks = nn.ModuleList([DexBlock(c) for _ in range(c.n_layers)])
            self.ln_f = nn.LayerNorm(c.d_model, eps=1e-5)
            self._init_weights()

        def _init_weights(self):
            resid_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
            nn.init.normal_(self.wte.weight, 0.0, 0.02)
            nn.init.normal_(self.wpe.weight, 0.0, 0.02)
            for block in self.blocks:
                nn.init.normal_(block.wqkv.weight, 0.0, 0.02)
                nn.init.normal_(block.wo.weight, 0.0, resid_std)
                nn.init.normal_(block.w1.weight, 0.0, 0.02)
                nn.init.normal_(block.w2.weight, 0.0, resid_std)
                nn.init.ones_(block.ln1.weight)
                nn.init.zeros_(block.ln1.bias)
                nn.init.ones_(block.ln2.weight)
                nn.init.zeros_(block.ln2.bias)
            nn.init.ones_(self.ln_f.weight)
            nn.init.zeros_(self.ln_f.bias)

        def forward(self, idx, targets=None):
            b, t = idx.shape
            pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
            x = self.wte(idx) + self.wpe(pos)
            for block in self.blocks:
                x = block(x)
            x = self.ln_f(x)
            logits = F.linear(x, self.wte.weight)
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    return DexNet(cfg)


def save_dex_bin(model, path: Path) -> None:
    import torch

    cfg = model.cfg
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [model.wte.weight, model.wpe.weight]
    for block in model.blocks:
        tensors.extend([
            block.ln1.weight,
            block.ln1.bias,
            block.wqkv.weight,
            block.wo.weight,
            block.ln2.weight,
            block.ln2.bias,
            block.w1.weight,
            block.w2.weight,
        ])
    tensors.extend([model.ln_f.weight, model.ln_f.bias])
    total = sum(t.numel() for t in tensors)
    assert total == cfg.param_count(), f"param count mismatch: {total} != {cfg.param_count()}"
    with path.open("wb") as f:
        f.write(CHECKPOINT_MAGIC)
        f.write(struct.pack(
            "<7Q",
            cfg.vocab_size,
            cfg.max_seq_len,
            cfg.n_layers,
            cfg.n_heads,
            cfg.d_model,
            cfg.d_ff,
            total,
        ))
        for t in tensors:
            f.write(t.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy().astype("<f4", copy=False).tobytes())


def load_dex_bin(path: Path, device: str):
    import numpy as np
    import torch

    with path.open("rb") as f:
        magic = f.read(8)
        if magic != CHECKPOINT_MAGIC:
            raise ValueError(f"invalid magic header: {magic!r}")
        vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff, total = struct.unpack("<7Q", f.read(56))
        cfg = DexConfig(vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff)
        cfg.validate()
        if total != cfg.param_count():
            raise ValueError(f"param count mismatch: {total} != {cfg.param_count()}")
        raw = np.frombuffer(f.read(total * 4), dtype="<f4").copy()

    model = build_torch_model(cfg)
    tensors = [model.wte.weight, model.wpe.weight]
    for block in model.blocks:
        tensors.extend([
            block.ln1.weight,
            block.ln1.bias,
            block.wqkv.weight,
            block.wo.weight,
            block.ln2.weight,
            block.ln2.bias,
            block.w1.weight,
            block.w2.weight,
        ])
    tensors.extend([model.ln_f.weight, model.ln_f.bias])

    offset = 0
    with torch.no_grad():
        for t in tensors:
            n = t.numel()
            t.copy_(torch.from_numpy(raw[offset:offset + n].reshape(t.shape)))
            offset += n
    return model.to(device)


def sample_text(model, prompt: str, max_new_tokens: int, temp: float, top_k: int, device: str) -> str:
    import torch
    import torch.nn.functional as F

    model.eval()
    tokens = list(prompt.encode("utf-8")) or [10]
    idx = torch.tensor([tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            ctx = idx[:, -model.cfg.max_seq_len:]
            logits, _ = model(ctx)
            last = logits[:, -1, :]
            if temp <= 0.0 or top_k == 1:
                nxt = torch.argmax(last, dim=-1, keepdim=True)
            else:
                scaled = last / temp
                if 0 < top_k < scaled.size(-1):
                    vals, _ = torch.topk(scaled, top_k)
                    scaled[scaled < vals[:, [-1]]] = float("-inf")
                probs = F.softmax(scaled, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
    model.train()
    return bytes(idx[0].tolist()).decode("utf-8", errors="replace")


def cmd_presets() -> None:
    for name, c in PRESETS.items():
        if name == "350m":
            continue
        p = c.param_count()
        ram_mb = (p * 16.0) / (1024.0 * 1024.0)
        print(f"{name:5s} | {p:13d} ({p/1e6:7.2f}M) | L={c.n_layers:2d} H={c.n_heads:2d} D={c.d_model:4d} FF={c.d_ff:4d} T={c.max_seq_len:4d} | fp32_state={ram_mb:7.1f} MB")


def cmd_train(args: argparse.Namespace) -> None:
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(args.seed)
    raw = Path(args.data).read_bytes()
    data = torch.tensor(list(raw), dtype=torch.long)
    split = max(args.seq_len + 2, (len(data) * 9) // 10)
    if len(data) - split > args.seq_len + 1:
        train_data, val_data = data[:split], data[split:]
    else:
        train_data, val_data = data, data

    if args.resume:
        model = load_dex_bin(Path(args.resume), device)
        print(f"Resumed weights from {args.resume}")
    else:
        cfg = build_config(args)
        model = build_torch_model(cfg).to(device)
    cfg = model.cfg
    seq_len = min(args.seq_len, cfg.max_seq_len)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    use_amp = device == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    print("=== Dex Cloud GPU Trainer (DEXGPT01) ===")
    print(f"Device: {device} | AMP: {amp_dtype if use_amp else 'fp32'}")
    print(f"Config: L={cfg.n_layers} H={cfg.n_heads} D={cfg.d_model} FF={cfg.d_ff} V={cfg.vocab_size} T={cfg.max_seq_len}")
    print(f"Parameters: {cfg.param_count():,} ({cfg.param_count()/1e6:.3f}M)")
    print(f"Dataset: {args.data} ({len(data):,} bytes; train={len(train_data):,}, val={len(val_data):,})")

    def get_batch(buf):
        starts = torch.randint(0, len(buf) - seq_len - 1, (args.batch,))
        x = torch.stack([buf[i:i + seq_len] for i in starts]).to(device)
        y = torch.stack([buf[i + 1:i + seq_len + 1] for i in starts]).to(device)
        return x, y

    @torch.no_grad()
    def eval_loss():
        model.eval()
        total = 0.0
        for _ in range(args.eval_batches):
            x, y = get_batch(val_data)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
            total += loss.item()
        model.train()
        return total / args.eval_batches

    print(f"step    0 | val_loss={eval_loss():.4f} (random byte baseline ~ {math.log(cfg.vocab_size):.4f})")
    t0 = time.time()
    out_path = Path(args.out)

    for step in range(1, args.steps + 1):
        ts = time.time()
        lr = cosine_lr(step - 1, args.steps, args.warmup, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
                scaled = loss / args.grad_accum
            scaler.scale(scaled).backward()
            loss_acc += loss.item() / args.grad_accum

        scaler.unscale_(optimizer)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item()
        scaler.step(optimizer)
        scaler.update()

        ms = (time.time() - ts) * 1000.0
        tok_s = (args.batch * seq_len * args.grad_accum) / max(1e-6, ms / 1000.0)
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            print(f"step {step:4d} | train_loss={loss_acc:.4f} | val_loss={eval_loss():.4f} | gnorm={gnorm:.3f} | lr={lr:.2e} | {ms:.0f}ms ({tok_s:.0f} tok/s)")
        elif step % max(1, args.eval_every // 5) == 0:
            print(f"step {step:4d} | train_loss={loss_acc:.4f} | gnorm={gnorm:.3f} | lr={lr:.2e} | {ms:.0f}ms ({tok_s:.0f} tok/s)")

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            save_dex_bin(model, out_path)
            print(f"Saved intermediate checkpoint to {out_path}")

    print(f"Training finished in {time.time() - t0:.1f}s.")
    save_dex_bin(model, out_path)
    print(f"Saved DEXGPT01 checkpoint to {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")

    if args.gen_tokens > 0:
        print(f"--- Dex sample ---")
        print(sample_text(model, args.prompt, args.gen_tokens, args.temp, args.top_k, device))
        print("------------------")


def cmd_generate(args: argparse.Namespace) -> None:
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_dex_bin(Path(args.model), device)
    print(f"Loaded {args.model} ({model.cfg.param_count()/1e6:.3f}M params) on {device}")
    print(sample_text(model, args.prompt, args.tokens, args.temp, args.top_k, device))


def main() -> None:
    parser = argparse.ArgumentParser(prog="dex_gpu.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("presets")

    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True)
    tr.add_argument("--out", default="dex_model.bin")
    tr.add_argument("--resume", default=None)
    tr.add_argument("--preset", default="10m")
    tr.add_argument("--layers", type=int, default=None)
    tr.add_argument("--heads", type=int, default=None)
    tr.add_argument("--d-model", type=int, default=None)
    tr.add_argument("--d-ff", type=int, default=None)
    tr.add_argument("--max-seq", type=int, default=None)
    tr.add_argument("--vocab", type=int, default=None)
    tr.add_argument("--steps", type=int, default=500)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--seq-len", type=int, default=256)
    tr.add_argument("--grad-accum", type=int, default=1)
    tr.add_argument("--lr", type=float, default=6e-4)
    tr.add_argument("--min-lr", type=float, default=6e-5)
    tr.add_argument("--warmup", type=int, default=50)
    tr.add_argument("--weight-decay", type=float, default=0.1)
    tr.add_argument("--max-grad-norm", type=float, default=1.0)
    tr.add_argument("--eval-every", type=int, default=50)
    tr.add_argument("--eval-batches", type=int, default=10)
    tr.add_argument("--save-every", type=int, default=0)
    tr.add_argument("--gen-tokens", type=int, default=200)
    tr.add_argument("--prompt", default="First Citizen:\n")
    tr.add_argument("--temp", type=float, default=0.85)
    tr.add_argument("--top-k", type=int, default=24)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--no-amp", action="store_true")
    tr.add_argument("--seed", type=int, default=1337)

    gen = sub.add_parser("generate")
    gen.add_argument("--model", required=True)
    gen.add_argument("--prompt", default="First Citizen:\n")
    gen.add_argument("--tokens", type=int, default=200)
    gen.add_argument("--temp", type=float, default=0.85)
    gen.add_argument("--top-k", type=int, default=24)
    gen.add_argument("--device", default="auto")

    args = parser.parse_args()
    if args.cmd == "presets":
        cmd_presets()
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "generate":
        cmd_generate(args)


if __name__ == "__main__":
    main()
