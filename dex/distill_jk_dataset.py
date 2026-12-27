import argparse
import gc
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_tamil_yt import (
    _cookie_args,
    _has_word_loop,
    _is_garbled_script_line,
    clean_vtt_content,
    write_splits,
)

DEFAULT_SYSTEM_PROMPT = (
    "நீ JK (@JK16377) மாதிரி தமிழ்லயும் ஆங்கிலத்துலயும் ஃபன்னா, கேஷுவலா பேசுற AI. "
    "இயல்பா, தெளிவா, நண்பரோட பேசுற மாதிரி பதில் சொல்லு."
)

DISTILL_SYSTEM = (
    "You convert noisy Tamil YouTube auto-caption transcripts into clean, natural "
    "conversational Q&A training data. Output ONLY JSON Lines (one JSON object per line), no markdown."
)

DISTILL_USER_TPL = """Below is a raw Tamil YouTube auto-caption chunk from creator JK (@JK16377).
It may have spacing issues or small speech-to-text typos.

Tasks:
1. Understand what JK is saying (ignore garbled words).
2. Output EXACTLY 2 short, funny, casual chat Q&A pairs in JK's style (1-2 properly punctuated sentences each):
   - Line 1: Tamil question -> natural Tamil answer.
   - Line 2: Tanglish or English question -> natural Tamil or Tanglish answer in JK's vibe.
3. Ground answers in the transcript topic. No robotic "#AI" text.
4. Output ONLY 2 JSON lines, nothing else:
{{"user": "...", "assistant": "..."}}
{{"user": "...", "assistant": "..."}}

Transcript chunk:
\"\"\"
{chunk}
\"\"\""""

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _chat_str(tok, msgs: Sequence[dict], add_gen: bool = False) -> str:
    try:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_gen,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_gen,
        )


def _load_hf_model_fp16(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16)


def _extract_json_array(text: str) -> List[dict]:
    if not text:
        return []
    candidates = [text.strip()]
    for m in JSON_FENCE_RE.finditer(text):
        candidates.insert(0, m.group(1).strip())

    for cand in candidates:
        lo = cand.find("[")
        hi = cand.rfind("]")
        if lo >= 0 and hi > lo:
            try:
                obj = json.loads(cand[lo : hi + 1])
                if isinstance(obj, list):
                    return [x for x in obj if isinstance(x, dict)]
            except json.JSONDecodeError:
                pass

    decoder = json.JSONDecoder()
    for cand in candidates:
        found: List[dict] = []
        pos = 0
        while pos < len(cand):
            brace = cand.find("{", pos)
            if brace < 0:
                break
            try:
                obj, end = decoder.raw_decode(cand, brace)
                if isinstance(obj, dict) and "user" in obj and "assistant" in obj:
                    found.append(obj)
                pos = end
            except json.JSONDecodeError:
                pos = brace + 1
        if found:
            return found
    return []


def _valid_pair(user: str, assistant: str) -> bool:
    u = user.strip()
    a = assistant.strip()
    if len(u) < 3 or len(u) > 300:
        return False
    if len(a) < 20 or len(a) > 1200:
        return False
    if _has_word_loop(a, max_consec=4):
        return False
    if _is_garbled_script_line(u) or _is_garbled_script_line(a):
        return False
    bad_markers = ("#AI", "How can I help you today", "As an AI language model")
    if any(b.lower() in a.lower() for b in bad_markers):
        return False
    return True


def build_chunks(path: Path, chunk_words: int = 200, min_words: int = 55, seed: int = 42) -> List[Tuple[int, str]]:
    raw = path.read_text(encoding="utf-8")
    docs = [d.strip() for d in raw.split("<EOS>") if d.strip()]
    chunks: List[Tuple[int, str]] = []
    cid = 0
    for doc in docs:
        words = doc.split()
        for start in range(0, len(words), chunk_words):
            piece = words[start : start + chunk_words]
            if len(piece) >= min_words:
                chunks.append((cid, " ".join(piece)))
                cid += 1
    rng = random.Random(seed)
    rng.shuffle(chunks)
    return chunks


def cmd_download(args: argparse.Namespace) -> None:
    if shutil.which("yt-dlp") is None:
        raise RuntimeError("yt-dlp not found. Install with: pip install yt-dlp")
    vtt_dir = Path(args.vtt_dir)
    vtt_dir.mkdir(parents=True, exist_ok=True)
    cookies_file = Path(args.cookies) if args.cookies else None
    cmd = [
        "yt-dlp",
        *_cookie_args(cookies_file),
        "--write-sub",
        "--write-auto-sub",
        "--sub-lang",
        args.lang,
        "--sub-format",
        "vtt",
        "--skip-download",
        "--ignore-errors",
        "--no-overwrites",
        "-o",
        str(vtt_dir / "%(id)s.%(ext)s"),
        *args.urls,
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=False)

    lang_vtts = sorted(vtt_dir.glob(f"*.{args.lang}.vtt"))
    vtt_files = lang_vtts if lang_vtts else sorted(vtt_dir.glob("*.vtt"))
    if not vtt_files:
        raise ValueError(f"no .vtt transcript files found in {vtt_dir}")
    print(f"Found {len(vtt_files)} transcript file(s) in {vtt_dir}. Cleaning with --join-lines...", flush=True)
    docs = [clean_vtt_content(p.read_text(encoding="utf-8", errors="replace")) for p in vtt_files]
    write_splits(
        docs,
        Path(args.out_dir),
        val_ratio=args.val_ratio,
        delimiter="<EOS>",
        min_chars=args.min_chars,
        seed=args.seed,
        join_lines=True,
    )


def cmd_distill(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    src_path = Path(args.input)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_path = out_path.with_suffix(".done.txt")

    all_chunks = build_chunks(src_path, chunk_words=args.chunk_words, min_words=55, seed=args.seed)
    if args.max_chunks > 0:
        all_chunks = all_chunks[: args.max_chunks]

    done_ids = set()
    if done_path.exists() and not args.overwrite:
        for ln in done_path.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s.isdigit():
                done_ids.add(int(s))

    seen_pairs = set()
    if out_path.exists() and not args.overwrite:
        with out_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                try:
                    rec = json.loads(line)
                    msgs = rec.get("messages", [])
                    if len(msgs) >= 3:
                        seen_pairs.add((msgs[1]["content"].strip(), msgs[2]["content"].strip()))
                except Exception:
                    continue

    pending = [(cid, txt) for cid, txt in all_chunks if cid not in done_ids]
    print(
        f"Chunks: total_target={len(all_chunks)}, already_done={len(all_chunks)-len(pending)}, "
        f"pending={len(pending)}, existing_pairs={len(seen_pairs)}",
        flush=True,
    )
    if not pending:
        print("Nothing left to distill.", flush=True)
        return

    assert torch.cuda.is_available() or args.allow_cpu, "No GPU detected! Switch Runtime -> T4 GPU."
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading teacher model={args.model} on {device} (fp16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = _load_hf_model_fp16(args.model).to(device)
    model.eval()

    stop_ids = sorted({
        i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
        if isinstance(i, int) and i >= 0
    })

    mode = "w" if args.overwrite else "a"
    kept_total = 0
    rejected_total = 0
    previewed = False
    t0 = time.time()

    with out_path.open(mode, encoding="utf-8") as fout, done_path.open(mode, encoding="utf-8") as fdone:
        for b_start in range(0, len(pending), args.batch_size):
            batch = pending[b_start : b_start + args.batch_size]
            prompts = []
            for _, chunk_txt in batch:
                msgs = [
                    {"role": "system", "content": DISTILL_SYSTEM},
                    {"role": "user", "content": DISTILL_USER_TPL.format(chunk=chunk_txt)},
                ]
                prompts.append(_chat_str(tok, msgs, add_gen=True))

            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1536,
            ).to(device)
            inp_len = enc["input_ids"].shape[1]

            with torch.no_grad():
                gen_kwargs = {
                    "max_new_tokens": args.max_new_tokens,
                    "eos_token_id": stop_ids,
                    "pad_token_id": tok.pad_token_id,
                }
                if args.temperature > 0:
                    gen_kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": 0.9})
                else:
                    gen_kwargs["do_sample"] = False
                out = model.generate(**enc, **gen_kwargs)

            for row_idx, (cid, _) in enumerate(batch):
                reply = tok.decode(out[row_idx, inp_len:], skip_special_tokens=True).strip()
                items = _extract_json_array(reply)
                if not previewed:
                    print(f"\n--- Distill preview (chunk {cid}) ---\n{reply[:700]}\n-----------------------------------\n", flush=True)
                    previewed = True

                chunk_kept = 0
                for obj in items:
                    u = str(obj.get("user", "")).strip()
                    a = str(obj.get("assistant", "")).strip()
                    if not _valid_pair(u, a) or (u, a) in seen_pairs:
                        rejected_total += 1
                        continue
                    seen_pairs.add((u, a))
                    rec = {
                        "chunk_id": cid,
                        "messages": [
                            {"role": "system", "content": args.system_prompt},
                            {"role": "user", "content": u},
                            {"role": "assistant", "content": a},
                        ],
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept_total += 1
                    chunk_kept += 1
                if not items:
                    rejected_total += 1
                    print(f"  [warn] chunk {cid}: no valid JSON extracted (raw={reply[:220]!r})", flush=True)
                elif chunk_kept == 0:
                    print(f"  [warn] chunk {cid}: parsed {len(items)} item(s) but all failed filter (sample={items[0]!r})", flush=True)
                if chunk_kept > 0:
                    fdone.write(f"{cid}\n")

            fout.flush()
            fdone.flush()
            done_now = b_start + len(batch)
            elapsed = max(time.time() - t0, 1e-3)
            rate = done_now / (elapsed / 60.0)
            eta = (len(pending) - done_now) / max(rate, 1e-4)
            print(
                f"[{done_now}/{len(pending)}] kept_new={kept_total} rejected={rejected_total} | "
                f"{rate:.1f} chunks/min | ETA {eta:.1f} min",
                flush=True,
            )
            if done_now >= 8 and kept_total == 0:
                raise RuntimeError(
                    f"Aborting early: 0 valid pairs kept after {done_now} chunks. Check preview/warnings above."
                )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Done distilling -> {out_path} (kept_new={kept_total}, total_unique_pairs={len(seen_pairs)})", flush=True)


def cmd_train(args: argparse.Namespace) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    assert torch.cuda.is_available(), "No GPU detected! Switch Runtime -> T4 GPU."
    data_path = Path(args.data)
    records = [json.loads(ln) for ln in data_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not records:
        raise ValueError(f"no records found in {data_path}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode_msgs(msgs: List[dict]) -> Optional[Dict[str, list]]:
        p_txt = _chat_str(tok, msgs[:2], add_gen=True)
        f_txt = _chat_str(tok, msgs, add_gen=False)
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        f_ids = tok(f_txt, add_special_tokens=False)["input_ids"]
        if len(p_ids) >= args.max_len - 16:
            return None
        f_ids = f_ids[: args.max_len]
        p_len = min(len(p_ids), len(f_ids))
        if len(f_ids) - p_len < 6:
            return None
        return {"input_ids": f_ids, "labels": [-100] * p_len + f_ids[p_len:]}

    by_chunk: Dict[int, List[Dict[str, list]]] = {}
    for rec in records:
        ex = encode_msgs(rec["messages"])
        if ex is None:
            continue
        cid = int(rec.get("chunk_id", -1))
        by_chunk.setdefault(cid, []).append(ex)

    chunk_ids = sorted(by_chunk.keys())
    rng = random.Random(args.seed)
    rng.shuffle(chunk_ids)
    n_val = max(1, int(round(len(chunk_ids) * args.val_ratio))) if len(chunk_ids) >= 2 else 0
    val_ids = set(chunk_ids[:n_val])

    train_items, val_items = [], []
    for cid, exs in by_chunk.items():
        if cid in val_ids:
            val_items.extend(exs)
        else:
            train_items.extend(exs)
    rng.shuffle(train_items)
    print(f"Distilled dataset: train={len(train_items)} pairs, valid={len(val_items)} pairs", flush=True)
    if not train_items:
        raise ValueError("no valid training examples encoded")

    base = _load_hf_model_fp16(args.model).to("cuda")
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()

    class ListDS(Dataset):
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            return self.data[i]

    def collate(batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        pad_id = tok.pad_token_id
        input_ids, attn, labels = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            pad = max_l - n
            input_ids.append(x["input_ids"] + [pad_id] * pad)
            attn.append([1] * n + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    out_dir = Path(args.out_dir)
    train_args = TrainingArguments(
        output_dir=str(out_dir / "lora"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp16=True,
        bf16=False,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ListDS(train_items),
        eval_dataset=ListDS(val_items) if val_items else None,
        data_collator=collate,
    )

    if val_items:
        print(f"Baseline val_loss: {trainer.evaluate()['eval_loss']:.4f}", flush=True)
    trainer.train()
    if val_items:
        print(f"Final val_loss:    {trainer.evaluate()['eval_loss']:.4f}", flush=True)

    model.eval()
    model.config.use_cache = True
    stop_ids = sorted({
        i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
        if isinstance(i, int) and i >= 0
    })
    for prompt in [
        "ஹலோ ப்ரோஸ்கீஸ்!",
        "மச்சான் இன்னைக்கு என்ன மேட்டர்?",
        "Introduce yourself in JK's style",
        "enna pandra",
    ]:
        msgs = [{"role": "system", "content": args.system_prompt}, {"role": "user", "content": prompt}]
        inp = _chat_str(tok, msgs, add_gen=True)
        enc = tok(inp, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.08,
                eos_token_id=stop_ids,
            )
        reply = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"\nYou > {prompt}\nJK  > {reply}", flush=True)

    merged_dir = out_dir / "merged_hf"
    merged = model.merge_and_unload().to(torch.float16)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    print(f"Saved merged fp16 model to {merged_dir}", flush=True)

    del trainer, model, merged, base
    gc.collect()
    torch.cuda.empty_cache()

    if args.export_gguf:
        llama_dir = Path(args.llama_dir)
        if not llama_dir.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
                check=True,
            )
        gguf_out = out_dir / args.gguf_name
        subprocess.run(
            [
                sys.executable,
                str(llama_dir / "convert_hf_to_gguf.py"),
                str(merged_dir),
                "--outfile",
                str(gguf_out),
                "--outtype",
                args.outtype,
            ],
            check=True,
        )
        print(f"GGUF ready: {gguf_out} ({gguf_out.stat().st_size / (1024*1024):.1f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="distill_jk_dataset.py")
    sub = parser.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download")
    dl.add_argument("--urls", nargs="+", required=True)
    dl.add_argument("--lang", default="ta")
    dl.add_argument("--vtt-dir", default="jk_vtt")
    dl.add_argument("--out-dir", default="data_tamil_jk")
    dl.add_argument("--cookies", default=None)
    dl.add_argument("--val-ratio", type=float, default=0.05)
    dl.add_argument("--min-chars", type=int, default=100)
    dl.add_argument("--seed", type=int, default=42)

    ds = sub.add_parser("distill")
    ds.add_argument("--input", required=True)
    ds.add_argument("--out", default="jk_distilled.jsonl")
    ds.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ds.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    ds.add_argument("--chunk-words", type=int, default=200)
    ds.add_argument("--max-chunks", type=int, default=200)
    ds.add_argument("--batch-size", type=int, default=4)
    ds.add_argument("--max-new-tokens", type=int, default=768)
    ds.add_argument("--temperature", type=float, default=0.3)
    ds.add_argument("--seed", type=int, default=42)
    ds.add_argument("--overwrite", action="store_true")
    ds.add_argument("--allow-cpu", action="store_true")

    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True)
    tr.add_argument("--model", default="Qwen/Qwen3-1.7B")
    tr.add_argument("--out-dir", default="qwen_jk_distilled")
    tr.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--batch-size", type=int, default=1)
    tr.add_argument("--grad-accum", type=int, default=16)
    tr.add_argument("--lr", type=float, default=1.2e-4)
    tr.add_argument("--lora-r", type=int, default=16)
    tr.add_argument("--max-len", type=int, default=1024)
    tr.add_argument("--val-ratio", type=float, default=0.05)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--export-gguf", action="store_true")
    tr.add_argument("--llama-dir", default="/content/llama.cpp")
    tr.add_argument("--gguf-name", default="qwen_jk_distilled_q8_0.gguf")
    tr.add_argument("--outtype", default="q8_0")

    args = parser.parse_args()
    if args.cmd == "download":
        cmd_download(args)
    elif args.cmd == "distill":
        cmd_distill(args)
    elif args.cmd == "train":
        cmd_train(args)


if __name__ == "__main__":
    main()
