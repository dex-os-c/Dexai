import argparse
import re
import time
import unicodedata
import urllib.request
from pathlib import Path

HF_DATASETS = {
    "sangraha": (
        "https://huggingface.co/datasets/ai4bharat/sangraha/resolve/main/verified/tam/data-{i}.parquet",
        53,
    ),
    "wiki": (
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ta/train-{i:05d}-of-00002.parquet",
        2,
    ),
}

ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff]")
MULTINEWLINE_RE = re.compile(r"\n{3,}")


def clean_doc(text: str, min_chars: int, min_tamil_ratio: float) -> str:
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = ZERO_WIDTH_RE.sub("", s)
    s = unicodedata.normalize("NFC", s)
    s = MULTINEWLINE_RE.sub("\n\n", s).strip()
    if len(s) < min_chars:
        return ""
    if min_tamil_ratio > 0.0:
        non_ws = 0
        tamil = 0
        for ch in s:
            if ch.isspace():
                continue
            non_ws += 1
            cp = ord(ch)
            if 0x0B80 <= cp <= 0x0BFF:
                tamil += 1
        if non_ws == 0 or (tamil / non_ws) < min_tamil_ratio:
            return ""
    return s


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "dexai/1.0"})
    t0 = time.time()
    last = t0
    got = 0
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as fout:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            chunk = resp.read(2 * 1024 * 1024)
            if not chunk:
                break
            fout.write(chunk)
            got += len(chunk)
            now = time.time()
            if now - last >= 5.0:
                rate = (got / (1024 * 1024)) / max(now - t0, 1e-4)
                pct = f" / {total/(1024*1024):.1f} MB" if total else ""
                print(f"  downloading {dst.name}: {got/(1024*1024):.1f} MB{pct} ({rate:.1f} MB/s)", flush=True)
                last = now
    print(f"  downloaded {dst.name}: {got/(1024*1024):.1f} MB in {time.time()-t0:.1f}s", flush=True)


def extract_corpus(args: argparse.Namespace) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required. Install with: pip install pyarrow") from exc

    url_tpl, max_shards = HF_DATASETS[args.source]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".cache_parquet"

    train_target = int(args.train_mb * 1024 * 1024)
    val_target = int(args.valid_mb * 1024 * 1024)
    tok_target = int(args.tok_mb * 1024 * 1024) if args.tok_mb > 0 else 0
    delim_bytes = args.delimiter.encode("utf-8")

    train_path = out_dir / "train.txt"
    val_path = out_dir / "valid.txt"
    tok_path = out_dir / "tok_sample.txt"

    train_bytes = 0
    val_bytes = 0
    tok_bytes = 0
    train_docs = 0
    val_docs = 0
    seen_docs = 0
    kept_docs = 0
    dropped_docs = 0
    t0 = time.time()
    last = t0

    tok_fout = tok_path.open("wb") if tok_target > 0 else None
    try:
        with train_path.open("wb") as ftrain, val_path.open("wb") as fval:
            for shard_idx in range(max_shards):
                if train_bytes >= train_target and val_bytes >= val_target:
                    break
                url = url_tpl.format(i=shard_idx)
                parquet_path = cache_dir / f"{args.source}_{shard_idx}.parquet"
                if not parquet_path.exists():
                    print(f"[shard {shard_idx}] Fetching {url}", flush=True)
                    download_file(url, parquet_path)
                else:
                    print(f"[shard {shard_idx}] Using cached {parquet_path}", flush=True)

                pf = pq.ParquetFile(parquet_path)
                if "text" not in pf.schema_arrow.names:
                    raise RuntimeError(f"missing 'text' column in {parquet_path.name}: {pf.schema_arrow.names}")

                for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
                    col = batch.column(0).to_pylist()
                    for raw in col:
                        seen_docs += 1
                        doc = clean_doc(raw, args.min_chars, args.min_tamil_ratio)
                        if not doc:
                            dropped_docs += 1
                            continue
                        kept_docs += 1
                        block = doc.encode("utf-8") + b"\n" + delim_bytes + b"\n"

                        to_val = (kept_docs % args.val_every == 0)
                        if to_val and val_bytes < val_target:
                            fval.write(block)
                            val_bytes += len(block)
                            val_docs += 1
                        elif train_bytes < train_target:
                            ftrain.write(block)
                            train_bytes += len(block)
                            train_docs += 1
                            if tok_fout is not None and tok_bytes < tok_target:
                                tok_fout.write(block)
                                tok_bytes += len(block)
                        elif val_bytes < val_target:
                            fval.write(block)
                            val_bytes += len(block)
                            val_docs += 1

                        if train_bytes >= train_target and val_bytes >= val_target:
                            break

                    now = time.time()
                    if now - last >= 5.0:
                        print(
                            f"  train={train_bytes/(1024*1024):.1f}/{args.train_mb:.0f} MB ({train_docs:,} docs) | "
                            f"val={val_bytes/(1024*1024):.1f}/{args.valid_mb:.0f} MB ({val_docs:,} docs) | "
                            f"dropped={dropped_docs:,}",
                            flush=True,
                        )
                        last = now

                    if train_bytes >= train_target and val_bytes >= val_target:
                        break

                del pf
                if not args.keep_parquet and parquet_path.exists():
                    try:
                        parquet_path.unlink()
                    except OSError:
                        pass
    finally:
        if tok_fout is not None:
            tok_fout.close()
        if not args.keep_parquet and cache_dir.exists():
            try:
                cache_dir.rmdir()
            except OSError:
                pass

    print(
        f"Done {args.source} in {time.time()-t0:.1f}s | seen={seen_docs:,} kept={kept_docs:,} dropped={dropped_docs:,}\n"
        f"  {train_path}: {train_bytes/(1024*1024):.2f} MB ({train_docs:,} docs)\n"
        f"  {val_path}: {val_bytes/(1024*1024):.2f} MB ({val_docs:,} docs)",
        flush=True,
    )
    if tok_target > 0:
        print(f"  {tok_path}: {tok_bytes/(1024*1024):.2f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="download_tamil_corpus.py")
    parser.add_argument("--source", choices=sorted(HF_DATASETS.keys()), default="sangraha")
    parser.add_argument("--out-dir", default="data_tamil_base")
    parser.add_argument("--train-mb", type=float, default=250.0)
    parser.add_argument("--valid-mb", type=float, default=10.0)
    parser.add_argument("--tok-mb", type=float, default=40.0)
    parser.add_argument("--val-every", type=int, default=25)
    parser.add_argument("--min-chars", type=int, default=120)
    parser.add_argument("--min-tamil-ratio", type=float, default=0.55)
    parser.add_argument("--delimiter", default="<EOS>")
    parser.add_argument("--keep-parquet", action="store_true")
    args = parser.parse_args()

    print(
        f"Downloading Tamil pretraining corpus source={args.source} -> {args.out_dir} "
        f"(train={args.train_mb} MB, val={args.valid_mb} MB, tok_sample={args.tok_mb} MB)",
        flush=True,
    )
    extract_corpus(args)


if __name__ == "__main__":
    main()
