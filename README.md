# Dexai

A GPT decoder-only Transformer written from scratch in pure Rust ([dex/src](dex/src)) with a matching PyTorch CUDA trainer ([dex/dex_gpu.py](dex/dex_gpu.py)) and a lossless byte-level BPE tokenizer ([dex/tokenizer.py](dex/tokenizer.py) / [dex/src/tokenizer.rs](dex/src/tokenizer.rs)) built for Indian languages (Tamil, Hindi) and English.

Both trainers share the **exact same `DEXGPT02` binary checkpoint format** (weights, AdamW `m`/`v` state, and step count), so you can train on a cloud GPU and resume or generate locally in pure Rust (or vice versa).

> **Note on `Src/BPE_Tokenizer.py`:** `Src/BPE_Tokenizer.py` is a short interactive learning script that calls `input()` on import and performs 3 character-level merges, so it is kept untouched and not reused directly. `dex/tokenizer.py` builds on `ex.py`'s byte-level BPE design with Indic-safe pre-tokenization (keeping Tamil/Devanagari vowel signs and virama attached to words), fast heap-based 32,000-token training, and streaming `.u32` export.

---

## Setup

### Python / Cloud GPU (Colab, Kaggle, RunPod, Lambda)
```bash
git clone https://github.com/dex-os-c/Dexai.git
cd Dexai/dex
pip install numpy torch
```
- `dex/tokenizer.py` uses only the Python standard library.
- `dex/dex_gpu.py` uses `numpy` (for `numpy.memmap` streaming) and `torch` (for CUDA training/generation with BF16/FP16 AMP).

### Rust (CPU)
- **Linux / macOS / Cloud:** `gcc`/`ld` is normally preinstalled — run `cargo` directly inside `dex/`.
- **Windows:** install either Visual Studio's *"Desktop development with C++"* workload (for `link.exe`) or the `stable-x86_64-pc-windows-gnu` toolchain.
- If your `C:` drive is tight on space, set `CARGO_TARGET_DIR` in your shell instead of editing repo files:
  ```powershell
  $env:CARGO_TARGET_DIR = "F:/dex/target"
  ```

---

## 1. Train the 32K BPE Tokenizer (Tamil, Hindi, English)

Combine Tamil, Hindi, and English plain-text files into one `dex-bpe-v1` JSON tokenizer readable by both Python and Rust:

```bash
cd dex
python tokenizer.py train --data tamil.txt hindi.txt english.txt --out dex_tok_32k.json --vocab-size 32000 --min-freq 2
```

Quick round-trip check:
```bash
python tokenizer.py test --tokenizer dex_tok_32k.json --text "வணக்கம் தமிழ்! नमस्ते हिंदी! Hello English!"
```

- Base tokens `0..255` are raw UTF-8 bytes, so **any** text (Tamil, Hindi, English, code, emojis) encodes and decodes back to the exact original string with no `<UNK>`.
- On a small corpus where fewer pairs hit `--min-freq 2`, training stops cleanly at the actual vocab size learned.

---

## 2. Pre-Tokenize Your Dataset (`.u32` for `memmap`)

For large datasets, encode once to flat little-endian `uint32` token IDs so neither trainer loads the full dataset into RAM:

**Python:**
```bash
python dex_gpu.py tokenize --tokenizer dex_tok_32k.json --data corpus.txt --out corpus.u32
```

**Rust:**
```bash
cargo run --release -- tokenize --tokenizer dex_tok_32k.json --data corpus.txt --out corpus.u32
```

If you pass a raw `.txt` file together with `--tokenizer` during training, both trainers stream-encode it into a temporary `.u32` file and clean it up automatically when finished.

---

## 3. Train a Model

By default, training `seq_len` matches the model's `max_seq_len` so **every position embedding gets trained**. Pass `--seq-len N` only if you want to lower it.

### Cloud GPU (`dex_gpu.py`)
```bash
# 10m preset with 32K BPE tokenizer (vocab_size auto-matches tokenizer)
python dex_gpu.py train --data corpus.u32 --tokenizer dex_tok_32k.json --preset 10m --out dex_10m.bin --steps 1000 --batch 32

# Custom parameter size
python dex_gpu.py train --data corpus.u32 --tokenizer dex_tok_32k.json --layers 12 --heads 8 --d-model 512 --d-ff 2048 --max-seq 512 --out dex_custom.bin --steps 2000

# Resume (restores weights + AdamW m/v + step count; trains 500 more steps)
python dex_gpu.py train --data corpus.u32 --tokenizer dex_tok_32k.json --resume dex_10m.bin --out dex_10m.bin --steps 500

# Save smaller inference-only weights (without optimizer state)
python dex_gpu.py train --data corpus.u32 --tokenizer dex_tok_32k.json --preset 10m --out dex_10m_slim.bin --steps 500 --weights-only
```

### Pure Rust (`cargo run --release`)
```bash
# Byte-level quick test (no tokenizer needed)
cargo run --release -- train --data ../Data/tinyshakespeare.txt --preset tiny --out dex_tiny.bin --steps 100

# With 32K BPE tokenizer and pre-tokenized .u32 data
cargo run --release -- train --data corpus.u32 --tokenizer dex_tok_32k.json --preset 10m --out dex_10m.bin --steps 200

# Resume (restores weights + AdamW m/v + step count)
cargo run --release -- train --data corpus.u32 --tokenizer dex_tok_32k.json --resume dex_10m.bin --out dex_10m.bin --steps 200
```

---

## 4. Generate Text

**Cloud GPU / Python:**
```bash
python dex_gpu.py generate --model dex_10m.bin --tokenizer dex_tok_32k.json --prompt "வணக்கம் " --tokens 200 --temp 0.85 --top-k 40
```

**Pure Rust:**
```bash
cargo run --release -- generate --model dex_10m.bin --tokenizer dex_tok_32k.json --prompt "नमस्ते " --tokens 200 --temp 0.85 --top-k 40
```

*(Omit `--tokenizer` when running byte-level `vocab_size=256` models.)*

---

## Presets

Run `python dex_gpu.py presets` or `cargo run --release -- presets`:

| Preset | Params (`vocab=256`) | Layers / Heads / `d_model` / `d_ff` / `max_seq` | fp32 state (`w+g+m+v`) |
|---|---:|---|---:|
| `tiny` | `837,888` (0.84M) | `4 / 4 / 128 / 512 / 128` | `12.8 MB` |
| `1m` | `1,051,392` (1.05M) | `5 / 4 / 128 / 512 / 256` | `16.0 MB` |
| `10m` | `10,005,120` (10.01M) | `8 / 8 / 320 / 1280 / 256` | `152.7 MB` |
| `30m` | `31,872,000` (31.87M) | `10 / 8 / 512 / 2048 / 512` | `486.3 MB` |
| `125m` | `128,441,856` (128.44M) | `18 / 12 / 768 / 3072 / 1024` | `1,959.9 MB` |
| `300m` | `303,400,960` (303.40M) | `24 / 16 / 1024 / 4096 / 1024` | `4,629.5 MB` |
| `1b` | `1,210,781,696` (1,210.78M) | `24 / 16 / 2048 / 8192 / 1024` | `18,475.1 MB` |

When using `--tokenizer` (e.g., `vocab_size=32000`), `wte` grows to `vocab_size * d_model` automatically (for `10m` with `vocab_size=32000`, total params = `20,163,200`). There is no 256-token limit anywhere — token IDs are `u32` throughout.

---

## Checkpoint Format (`DEXGPT02`)

Little-endian 80-byte header:
- `0..8`: magic `DEXGPT02`
- `8..80`: 9 `u64` fields: `vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff, total_params, step, flags`
- `params`: `total_params` `f32` values (`wte`, `wpe`, per-layer `ln1_g, ln1_b, wqkv, wo, ln2_g, ln2_b, w1, w2`, then `ln_f_g, ln_f_b`)
- If `flags & 1 != 0`: `opt_m` (`total_params` `f32` values) followed by `opt_v` (`total_params` `f32` values)

Legacy `DEXGPT01` checkpoints can still be loaded (weights only, starting at `step=0`).

---

## Tests

**Rust** (finite-difference gradient check, KV-cache parity, overfitting, `DEXGPT02` optimizer resume round-trip, `DEXGPT01` load, `vocab > 256` with `u32` IDs, `seq_len` defaults, Indic-safe tokenizer round-trip):
```bash
cd dex
cargo test --release -- --nocapture
```

**Python:**
```bash
cd dex
python -m py_compile tokenizer.py dex_gpu.py
```
