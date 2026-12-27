import argparse
import math
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from tokenizer import BPETokenizer

CHECKPOINT_MAGIC_V2 = b"DEXGPT02"
CHECKPOINT_MAGIC_V1 = b"DEXGPT01"
FLAG_HAS_OPTIMIZER = 1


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
        assert self.vocab_size > 0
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


def resolve_seq_len(requested: Optional[int], max_seq_len: int) -> int:
    seq_len = max_seq_len if requested is None else min(requested, max_seq_len)
    if seq_len <= 0:
        raise ValueError("--seq-len must be > 0")
    return seq_len


def build_config(args: argparse.Namespace, tok_vocab_size: Optional[int] = None) -> DexConfig:
    base = PRESETS[args.preset.lower()]
    d_model = args.d_model if args.d_model is not None else base.d_model
    d_ff = args.d_ff if args.d_ff is not None else (d_model * 4 if args.d_model is not None else base.d_ff)
    vocab_size = base.vocab_size
    if tok_vocab_size is not None:
        vocab_size = tok_vocab_size
    if args.vocab is not None:
        vocab_size = args.vocab
    cfg = DexConfig(
        vocab_size=vocab_size,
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


def is_token_file(path: Path) -> bool:
    return path.suffix.lower() in (".u32", ".tokens")


def open_dataset_memmap(
    data_path: Path,
    tokenizer: Optional[BPETokenizer] = None,
) -> Tuple[np.memmap, Optional[Path]]:
    if is_token_file(data_path):
        size = data_path.stat().st_size
        if size % 4 != 0:
            raise ValueError(f"token file {data_path} size ({size}) is not divisible by 4")
        return np.memmap(data_path, dtype="<u4", mode="r"), None

    if tokenizer is not None:
        tmp = Path(tempfile.gettempdir()) / f"dex_gpu_tokens_{data_path.stem}_{int(time.time() * 1000)}.u32"
        n = tokenizer.encode_file_to_u32(data_path, tmp)
        print(f"Stream-tokenized {data_path} -> {tmp} ({n:,} uint32 tokens)")
        return np.memmap(tmp, dtype="<u4", mode="r"), tmp

    return np.memmap(data_path, dtype=np.uint8, mode="r"), None


def save_dex_bin_raw(
    path: Path,
    cfg: DexConfig,
    params: np.ndarray,
    step: int = 0,
    opt_m: Optional[np.ndarray] = None,
    opt_v: Optional[np.ndarray] = None,
) -> None:
    total = cfg.param_count()
    if params.size != total:
        raise ValueError(f"param count mismatch: {params.size} != {total}")
    has_opt = opt_m is not None and opt_v is not None
    if has_opt and (opt_m.size != total or opt_v.size != total):
        raise ValueError("optimizer state size mismatch")

    flags = FLAG_HAS_OPTIMIZER if has_opt else 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(CHECKPOINT_MAGIC_V2)
        f.write(struct.pack(
            "<9Q",
            cfg.vocab_size,
            cfg.max_seq_len,
            cfg.n_layers,
            cfg.n_heads,
            cfg.d_model,
            cfg.d_ff,
            total,
            int(step),
            flags,
        ))
        f.write(np.asarray(params, dtype="<f4").tobytes())
        if has_opt:
            f.write(np.asarray(opt_m, dtype="<f4").tobytes())
            f.write(np.asarray(opt_v, dtype="<f4").tobytes())


def load_dex_bin_raw(
    path: Path,
    load_optimizer: bool = True,
) -> Tuple[DexConfig, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], int]:
    with path.open("rb") as f:
        magic = f.read(8)
        if magic == CHECKPOINT_MAGIC_V2:
            vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff, total, step, flags = struct.unpack(
                "<9Q", f.read(72)
            )
        elif magic == CHECKPOINT_MAGIC_V1:
            vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff, total = struct.unpack(
                "<7Q", f.read(56)
            )
            step = 0
            flags = 0
        else:
            raise ValueError(f"invalid magic header: {magic!r}")

        cfg = DexConfig(vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff)
        cfg.validate()
        if total != cfg.param_count():
            raise ValueError(f"param count mismatch: {total} != {cfg.param_count()}")

        params = np.fromfile(f, dtype="<f4", count=total)
        if params.size != total:
            raise ValueError("truncated checkpoint params")

        opt_m = None
        opt_v = None
        if load_optimizer and (flags & FLAG_HAS_OPTIMIZER) != 0:
            opt_m = np.fromfile(f, dtype="<f4", count=total)
            opt_v = np.fromfile(f, dtype="<f4", count=total)
            if opt_m.size != total or opt_v.size != total:
                raise ValueError("truncated checkpoint optimizer state")

    return cfg, params, opt_m, opt_v, int(step)


def _model_tensors(model):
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
    return tensors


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


def save_dex_bin(model, path: Path, step: int = 0, optimizer=None) -> None:
    import torch

    tensors = _model_tensors(model)
    total = sum(t.numel() for t in tensors)
    assert total == model.cfg.param_count(), f"param count mismatch: {total} != {model.cfg.param_count()}"

    def flatten(items):
        out = np.empty(total, dtype="<f4")
        offset = 0
        for arr in items:
            n = arr.size
            out[offset:offset + n] = arr.reshape(-1)
            offset += n
        return out

    params_flat = flatten([
        t.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()
        for t in tensors
    ])
    opt_m = None
    opt_v = None
    if optimizer is not None:
        m_parts = []
        v_parts = []
        for t in tensors:
            st = optimizer.state.get(t, {})
            if "exp_avg" in st and "exp_avg_sq" in st:
                m_parts.append(st["exp_avg"].detach().to(dtype=torch.float32, device="cpu").contiguous().numpy())
                v_parts.append(st["exp_avg_sq"].detach().to(dtype=torch.float32, device="cpu").contiguous().numpy())
            else:
                zeros = np.zeros(t.shape, dtype="<f4")
                m_parts.append(zeros)
                v_parts.append(zeros)
        opt_m = flatten(m_parts)
        opt_v = flatten(v_parts)

    save_dex_bin_raw(path, model.cfg, params_flat, step=step, opt_m=opt_m, opt_v=opt_v)


def load_dex_bin(path: Path, device: str, load_optimizer: bool = True):
    import torch

    cfg, params_flat, opt_m, opt_v, step = load_dex_bin_raw(path, load_optimizer=load_optimizer)
    model = build_torch_model(cfg)
    tensors = _model_tensors(model)

    offset = 0
    with torch.no_grad():
        for t in tensors:
            n = t.numel()
            t.copy_(torch.from_numpy(params_flat[offset:offset + n].reshape(t.shape).copy()))
            offset += n

    model = model.to(device)
    opt_state = None
    if opt_m is not None and opt_v is not None:
        opt_state = (opt_m, opt_v, step)
    return model, opt_state, step


def restore_optimizer_state(optimizer, model, opt_state) -> None:
    import torch

    opt_m, opt_v, step = opt_state
    tensors = _model_tensors(model)
    offset = 0
    for t in tensors:
        n = t.numel()
        m_arr = opt_m[offset:offset + n].reshape(t.shape).copy()
        v_arr = opt_v[offset:offset + n].reshape(t.shape).copy()
        optimizer.state[t] = {
            "step": torch.tensor(float(step), dtype=torch.float32),
            "exp_avg": torch.from_numpy(m_arr).to(device=t.device, dtype=t.dtype),
            "exp_avg_sq": torch.from_numpy(v_arr).to(device=t.device, dtype=t.dtype),
        }
        offset += n


def sample_text(
    model,
    prompt: str,
    max_new_tokens: int,
    temp: float,
    top_k: int,
    device: str,
    tokenizer: Optional[BPETokenizer] = None,
    skip_special_tokens: bool = True,
) -> str:
    import torch
    import torch.nn.functional as F

    model.eval()
    if tokenizer is not None:
        tokens = tokenizer.encode(prompt) or [10]
    else:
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
    ids = idx[0].tolist()
    if tokenizer is not None:
        return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
    return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


def cmd_presets() -> None:
    print("Presets (byte-level vocab=256; pass --tokenizer or --vocab 32000 for BPE):")
    for name, c in PRESETS.items():
        if name == "350m":
            continue
        p = c.param_count()
        ram_mb = (p * 16.0) / (1024.0 * 1024.0)
        print(f"{name:5s} | {p:13d} ({p/1e6:7.2f}M) | L={c.n_layers:2d} H={c.n_heads:2d} D={c.d_model:4d} FF={c.d_ff:4d} T={c.max_seq_len:4d} | fp32_state={ram_mb:7.1f} MB")


def cmd_tokenize(args: argparse.Namespace) -> None:
    tok = BPETokenizer.load(Path(args.tokenizer))
    n = tok.encode_file_to_u32(
        Path(args.data),
        Path(args.out),
        add_bos=args.add_bos,
        add_eos=args.add_eos,
    )
    print(f"Encoded {args.data} -> {args.out} ({n:,} uint32 tokens, vocab_size={tok.vocab_size})")


def _close_memmap(mm, temp_path: Optional[Path]) -> None:
    if mm is not None and getattr(mm, "_mmap", None) is not None:
        mm._mmap.close()
    if temp_path is not None and temp_path.exists():
        try:
            temp_path.unlink()
        except OSError:
            pass


def _maybe_preload_ram(mm: np.memmap, temp_path: Optional[Path], preload: bool, label: str):
    if not preload:
        return mm, mm, temp_path, False
    arr = np.array(mm, copy=True)
    _close_memmap(mm, temp_path)
    mb = arr.nbytes / (1024 * 1024)
    print(f"Preloaded {label} dataset into System RAM: {mb:.1f} MB ({arr.shape[0]:,} tokens)", flush=True)
    return arr, None, None, True


def compute_step_lr(
    step: int,
    start_step: int,
    total_steps: int,
    run_steps: int,
    warmup: int,
    max_lr: float,
    min_lr: float,
    fresh_lr: bool,
) -> float:
    if fresh_lr:
        return cosine_lr(step - start_step - 1, run_steps, warmup, max_lr, min_lr)
    return cosine_lr(step - 1, total_steps, warmup, max_lr, min_lr)


def cmd_train(args: argparse.Namespace) -> None:
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = BPETokenizer.load(Path(args.tokenizer)) if args.tokenizer else None

    if args.resume:
        base_model, opt_state, start_step = load_dex_bin(Path(args.resume), device, load_optimizer=True)
        if opt_state is not None:
            print(f"Resumed weights + AdamW state from {args.resume} at step {start_step}")
        else:
            print(f"Resumed weights from {args.resume} at step {start_step} (no optimizer state in checkpoint)")
    else:
        cfg = build_config(args, tokenizer.vocab_size if tokenizer is not None else None)
        torch.manual_seed(args.seed)
        base_model = build_torch_model(cfg).to(device)
        opt_state = None
        start_step = 0

    cfg = base_model.cfg
    if tokenizer is not None and tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError(f"tokenizer vocab_size ({tokenizer.vocab_size}) != model vocab_size ({cfg.vocab_size})")

    seq_len = resolve_seq_len(args.seq_len, cfg.max_seq_len)
    torch.manual_seed(args.seed + start_step)

    train_raw_mmap, temp_train_u32 = open_dataset_memmap(Path(args.data), tokenizer)
    train_src, train_mmap, temp_train_u32, train_preloaded = _maybe_preload_ram(
        train_raw_mmap, temp_train_u32, args.preload_ram, "train"
    )
    val_mmap = None
    temp_val_u32 = None
    val_src = train_src
    try:
        if args.val_data:
            val_raw_mmap, temp_val_u32 = open_dataset_memmap(Path(args.val_data), tokenizer)
            val_src, val_mmap, temp_val_u32, _ = _maybe_preload_ram(
                val_raw_mmap, temp_val_u32, args.preload_ram, "val"
            )
            train_lo, train_hi = 0, int(train_src.shape[0])
            val_lo, val_hi = 0, int(val_src.shape[0])
            if train_hi <= seq_len + 1:
                raise ValueError(f"train dataset too short ({train_hi} tokens) for seq_len={seq_len}")
            if val_hi <= seq_len + 1:
                raise ValueError(f"val dataset too short ({val_hi} tokens) for seq_len={seq_len}")
        else:
            val_src = train_src
            n_tokens = int(train_src.shape[0])
            if n_tokens <= seq_len + 1:
                raise ValueError(f"dataset too short ({n_tokens} tokens) for seq_len={seq_len}")
            split = max(seq_len + 2, (n_tokens * 9) // 10)
            if n_tokens - split > seq_len + 1:
                train_lo, train_hi, val_lo, val_hi = 0, split, split, n_tokens
            else:
                train_lo, train_hi, val_lo, val_hi = 0, n_tokens, 0, n_tokens

        decay = [p for _, p in base_model.named_parameters() if p.dim() >= 2]
        nodecay = [p for _, p in base_model.named_parameters() if p.dim() < 2]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        if opt_state is not None:
            restore_optimizer_state(optimizer, base_model, opt_state)

        train_model = base_model
        if args.compile and hasattr(torch, "compile"):
            try:
                train_model = torch.compile(base_model)
                print("Enabled torch.compile() on model.", flush=True)
            except Exception as exc:
                print(f"torch.compile() skipped: {exc}", flush=True)
                train_model = base_model

        use_amp = device == "cuda" and not args.no_amp
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        total_steps = start_step + args.steps
        sample_every = args.eval_every if args.sample_every is None else args.sample_every
        use_pin = device == "cuda"
        data_mode = "ram" if train_preloaded else "memmap"
        state_mb = (cfg.param_count() * 16.0) / (1024.0 * 1024.0)

        print("=== Dex Cloud GPU Trainer (DEXGPT02) ===")
        print(f"Device: {device} | AMP: {amp_dtype if use_amp else 'fp32'} | compile: {train_model is not base_model}")
        print(f"Config: L={cfg.n_layers} H={cfg.n_heads} D={cfg.d_model} FF={cfg.d_ff} V={cfg.vocab_size} T={cfg.max_seq_len}")
        print(f"Parameters: {cfg.param_count():,} ({cfg.param_count()/1e6:.3f}M) | fp32 state (w+g+m+v): {state_mb:.1f} MB")
        val_label = args.val_data if args.val_data else "90/10 split"
        print(f"Dataset ({data_mode}): train={args.data} ({train_hi-train_lo:,} tokens) | val={val_label} ({val_hi-val_lo:,} tokens)")
        print(
            f"Training: steps={start_step+1}..={total_steps} (+{args.steps}) batch={args.batch} "
            f"seq_len={seq_len} grad_accum={args.grad_accum} tok/step={args.batch*seq_len*args.grad_accum:,} "
            f"sample_every={sample_every} fresh_lr={args.fresh_lr}"
        )

        def get_batch(src, lo: int, hi: int):
            starts = np.random.randint(lo, hi - seq_len - 1, size=args.batch)
            x_np = np.stack([src[i:i + seq_len] for i in starts]).astype(np.int64, copy=False)
            y_np = np.stack([src[i + 1:i + seq_len + 1] for i in starts]).astype(np.int64, copy=False)
            x_t = torch.from_numpy(x_np)
            y_t = torch.from_numpy(y_np)
            if use_pin:
                x_t = x_t.pin_memory().to(device, non_blocking=True)
                y_t = y_t.pin_memory().to(device, non_blocking=True)
            else:
                x_t = x_t.to(device)
                y_t = y_t.to(device)
            return x_t, y_t

        @torch.no_grad()
        def eval_loss():
            train_model.eval()
            total = 0.0
            for _ in range(args.eval_batches):
                x, y = get_batch(val_src, val_lo, val_hi)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    _, loss = train_model(x, y)
                total += loss.item()
            train_model.train()
            return total / args.eval_batches

        np.random.seed(args.seed + start_step)
        print(f"step {start_step:4d} | val_loss={eval_loss():.4f} (random baseline ~ {math.log(cfg.vocab_size):.4f})", flush=True)
        t0 = time.time()
        out_path = Path(args.out)

        for step in range(start_step + 1, total_steps + 1):
            ts = time.time()
            lr = compute_step_lr(
                step, start_step, total_steps, args.steps, args.warmup, args.lr, args.min_lr, args.fresh_lr
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(args.grad_accum):
                x, y = get_batch(train_src, train_lo, train_hi)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    _, loss = train_model(x, y)
                    scaled = loss / args.grad_accum
                scaler.scale(scaled).backward()
                loss_acc += loss.item() / args.grad_accum

            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.max_grad_norm).item()
            scaler.step(optimizer)
            scaler.update()

            ms = (time.time() - ts) * 1000.0
            tok_s = (args.batch * seq_len * args.grad_accum) / max(1e-6, ms / 1000.0)
            if step == start_step + 1 and device == "cuda":
                alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                res_gb = torch.cuda.memory_reserved() / (1024 ** 3)
                print(f"GPU VRAM after step {step}: allocated={alloc_gb:.2f} GB, reserved={res_gb:.2f} GB", flush=True)
            if step == start_step + 1 or step % args.eval_every == 0 or step == total_steps:
                print(
                    f"step {step:4d} | train_loss={loss_acc:.4f} | val_loss={eval_loss():.4f} | "
                    f"gnorm={gnorm:.3f} | lr={lr:.2e} | {ms:.0f}ms ({tok_s:.0f} tok/s)",
                    flush=True,
                )
            elif step % max(1, args.eval_every // 5) == 0:
                print(
                    f"step {step:4d} | train_loss={loss_acc:.4f} | gnorm={gnorm:.3f} | "
                    f"lr={lr:.2e} | {ms:.0f}ms ({tok_s:.0f} tok/s)",
                    flush=True,
                )

            if args.gen_tokens > 0 and sample_every > 0 and step % sample_every == 0 and step < total_steps:
                print(f"--- Dex sample (step {step}) ---", flush=True)
                print(
                    sample_text(base_model, args.prompt, args.gen_tokens, args.temp, args.top_k, device, tokenizer, skip_special_tokens=False),
                    flush=True,
                )
                print("--------------------------------", flush=True)

            if args.save_every > 0 and step % args.save_every == 0 and step < total_steps:
                save_dex_bin(base_model, out_path, step=step, optimizer=None if args.weights_only else optimizer)
                print(f"Saved intermediate checkpoint to {out_path}", flush=True)

        print(f"Training finished in {time.time() - t0:.1f}s.")
        save_dex_bin(base_model, out_path, step=total_steps, optimizer=None if args.weights_only else optimizer)
        print(
            f"Saved DEXGPT02 checkpoint to {out_path} "
            f"({out_path.stat().st_size / (1024*1024):.2f} MB, step={total_steps}, optimizer={not args.weights_only})"
        )

        if args.gen_tokens > 0:
            print(f"--- Dex sample (final step {total_steps}) ---")
            print(sample_text(base_model, args.prompt, args.gen_tokens, args.temp, args.top_k, device, tokenizer, skip_special_tokens=False))
            print("--------------------------------------")
    finally:
        _close_memmap(val_mmap, temp_val_u32)
        _close_memmap(train_mmap, temp_train_u32)
        del val_mmap, train_mmap, val_src, train_src


def cmd_generate(args: argparse.Namespace) -> None:
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BPETokenizer.load(Path(args.tokenizer)) if args.tokenizer else None
    model, _, step = load_dex_bin(Path(args.model), device, load_optimizer=False)
    if tokenizer is not None and tokenizer.vocab_size != model.cfg.vocab_size:
        raise ValueError(f"tokenizer vocab_size ({tokenizer.vocab_size}) != model vocab_size ({model.cfg.vocab_size})")
    print(f"Loaded {args.model} ({model.cfg.param_count()/1e6:.3f}M params, vocab={model.cfg.vocab_size}, step={step}) on {device}")
    print(sample_text(model, args.prompt, args.tokens, args.temp, args.top_k, device, tokenizer, skip_special_tokens=not args.show_specials))


def generate_reply_ids(
    model,
    prompt_ids: list,
    max_new_tokens: int,
    temp: float,
    top_k: int,
    device: str,
    stop_id: Optional[int] = None,
) -> list:
    import torch
    import torch.nn.functional as F

    model.eval()
    idx = torch.tensor([prompt_ids or [10]], dtype=torch.long, device=device)
    new_ids = []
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
            tok_id = int(nxt.item())
            if stop_id is not None and tok_id == stop_id:
                break
            new_ids.append(tok_id)
            idx = torch.cat([idx, nxt], dim=1)
    return new_ids


def cmd_chat(args: argparse.Namespace) -> None:
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BPETokenizer.load(Path(args.tokenizer)) if args.tokenizer else None
    model, _, step = load_dex_bin(Path(args.model), device, load_optimizer=False)
    if tokenizer is not None and tokenizer.vocab_size != model.cfg.vocab_size:
        raise ValueError(f"tokenizer vocab_size ({tokenizer.vocab_size}) != model vocab_size ({model.cfg.vocab_size})")

    eos_id = tokenizer.special_to_id.get("<EOS>") if tokenizer is not None else None
    mode = "raw completion" if args.raw else "chat (User:/Dex:)"
    print(f"Loaded {args.model} ({model.cfg.param_count()/1e6:.3f}M params, step={step}) on {device} | mode={mode}")
    print("Type 'exit' or 'quit' to stop, 'reset' to clear history.")

    history = ""
    while True:
        try:
            user = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.lower() in ("exit", "quit"):
            break
        if user.lower() == "reset":
            history = ""
            print("(history cleared)")
            continue

        if args.raw:
            prompt_text = user
        else:
            prompt_text = f"{history}User: {user}\nDex:"

        prompt_ids = tokenizer.encode(prompt_text) if tokenizer is not None else list(prompt_text.encode("utf-8"))
        max_ctx = max(1, model.cfg.max_seq_len - 1)
        prompt_ids = prompt_ids[-max_ctx:]
        reply_ids = generate_reply_ids(model, prompt_ids, args.tokens, args.temp, args.top_k, device, stop_id=eos_id)
        reply = (
            tokenizer.decode(reply_ids, skip_special_tokens=True)
            if tokenizer is not None
            else bytes(i for i in reply_ids if i < 256).decode("utf-8", errors="replace")
        )
        if not args.raw and "\nUser:" in reply:
            reply = reply.split("\nUser:", 1)[0]
        reply = reply.strip()
        print(f"Dex > {reply}")
        if not args.raw:
            history = f"{history}User: {user}\nDex: {reply}\n"


def main() -> None:
    parser = argparse.ArgumentParser(prog="dex_gpu.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("presets")

    tk = sub.add_parser("tokenize")
    tk.add_argument("--tokenizer", required=True)
    tk.add_argument("--data", required=True)
    tk.add_argument("--out", required=True)
    tk.add_argument("--add-bos", action="store_true")
    tk.add_argument("--add-eos", action="store_true")

    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True)
    tr.add_argument("--val-data", default=None)
    tr.add_argument("--out", default="dex_10m.bin")
    tr.add_argument("--resume", default=None)
    tr.add_argument("--tokenizer", default=None)
    tr.add_argument("--preset", default="10m")
    tr.add_argument("--layers", type=int, default=None)
    tr.add_argument("--heads", type=int, default=None)
    tr.add_argument("--d-model", type=int, default=None)
    tr.add_argument("--d-ff", type=int, default=None)
    tr.add_argument("--max-seq", type=int, default=None)
    tr.add_argument("--vocab", type=int, default=None)
    tr.add_argument("--steps", type=int, default=500)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--seq-len", type=int, default=None)
    tr.add_argument("--grad-accum", type=int, default=1)
    tr.add_argument("--lr", type=float, default=6e-4)
    tr.add_argument("--min-lr", type=float, default=6e-5)
    tr.add_argument("--warmup", type=int, default=50)
    tr.add_argument("--weight-decay", type=float, default=0.1)
    tr.add_argument("--max-grad-norm", type=float, default=1.0)
    tr.add_argument("--eval-every", type=int, default=50)
    tr.add_argument("--eval-batches", type=int, default=10)
    tr.add_argument("--sample-every", type=int, default=None)
    tr.add_argument("--save-every", type=int, default=0)
    tr.add_argument("--weights-only", action="store_true")
    tr.add_argument("--preload-ram", action="store_true")
    tr.add_argument("--compile", action="store_true")
    tr.add_argument("--fresh-lr", action="store_true")
    tr.add_argument("--gen-tokens", type=int, default=200)
    tr.add_argument("--prompt", default="Once upon a time")
    tr.add_argument("--temp", type=float, default=0.85)
    tr.add_argument("--top-k", type=int, default=24)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--no-amp", action="store_true")
    tr.add_argument("--seed", type=int, default=1337)

    gen = sub.add_parser("generate")
    gen.add_argument("--model", required=True)
    gen.add_argument("--tokenizer", default=None)
    gen.add_argument("--prompt", default="Once upon a time")
    gen.add_argument("--tokens", type=int, default=200)
    gen.add_argument("--temp", type=float, default=0.85)
    gen.add_argument("--top-k", type=int, default=24)
    gen.add_argument("--show-specials", action="store_true")
    gen.add_argument("--device", default="auto")

    ch = sub.add_parser("chat")
    ch.add_argument("--model", required=True)
    ch.add_argument("--tokenizer", default=None)
    ch.add_argument("--tokens", type=int, default=160)
    ch.add_argument("--temp", type=float, default=0.8)
    ch.add_argument("--top-k", type=int, default=40)
    ch.add_argument("--raw", action="store_true")
    ch.add_argument("--device", default="auto")

    args = parser.parse_args()
    if args.cmd == "presets":
        cmd_presets()
    elif args.cmd == "tokenize":
        cmd_tokenize(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "chat":
        cmd_chat(args)


if __name__ == "__main__":
    main()
