import argparse
import time
import urllib.request
from pathlib import Path

HF_BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
RAW_DELIM = b"<|endoftext|>"

VERSION_FILES = {
    "v2": ("TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"),
    "v1": ("TinyStories-train.txt", "TinyStories-valid.txt"),
}


def download_and_write_stories(
    url: str,
    out_path: Path,
    max_mb: float,
    delimiter: str = "<EOS>",
    chunk_bytes: int = 1024 * 1024,
) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    delim_bytes = delimiter.encode("utf-8")
    max_bytes = int(max_mb * 1024 * 1024) if max_mb > 0 else 0
    headers = {"User-Agent": "dexai/1.0"}
    if max_bytes > 0:
        headers["Range"] = f"bytes=0-{max_bytes + 65535}"

    req = urllib.request.Request(url, headers=headers)
    buf = bytearray()
    total_read = 0
    total_written = 0
    stories = 0
    dropped_opening = False
    t0 = time.time()
    last_report = t0

    def emit_story(fout, raw_story: bytes) -> None:
        nonlocal total_written, stories
        text = raw_story.strip()
        if not text:
            return
        chunk = text + b"\n" + delim_bytes + b"\n"
        fout.write(chunk)
        total_written += len(chunk)
        stories += 1

    with urllib.request.urlopen(req, timeout=60) as resp, out_path.open("wb") as fout:
        while True:
            piece = resp.read(chunk_bytes)
            if not piece:
                break
            buf.extend(piece)
            total_read += len(piece)

            while True:
                idx = buf.find(RAW_DELIM)
                if idx < 0:
                    break
                story = bytes(buf[:idx])
                del buf[:idx + len(RAW_DELIM)]
                if not dropped_opening and not story.strip().startswith((b"Once", b"One", b"There", b"A ", b"The ", b"Tom", b"Lily", b"In ", b"On ")):
                    dropped_opening = True
                    if len(story.strip()) < 400 and story[:1].islower():
                        continue
                dropped_opening = True
                emit_story(fout, story)
                if max_bytes > 0 and total_written >= max_bytes:
                    break

            now = time.time()
            if now - last_report >= 5.0:
                rate = (total_read / (1024 * 1024)) / max(now - t0, 1e-4)
                print(
                    f"  {out_path.name}: read {total_read/(1024*1024):.1f} MB | "
                    f"wrote {total_written/(1024*1024):.1f} MB | {stories:,} stories | {rate:.2f} MB/s",
                    flush=True,
                )
                last_report = now

            if max_bytes > 0 and total_written >= max_bytes:
                break

        if max_bytes == 0 and buf.strip():
            emit_story(fout, bytes(buf))

    elapsed = time.time() - t0
    print(
        f"Done {out_path}: {total_written/(1024*1024):.2f} MB ({total_written:,} bytes), "
        f"{stories:,} stories in {elapsed:.1f}s",
        flush=True,
    )
    return total_written, stories


def main() -> None:
    parser = argparse.ArgumentParser(prog="download_tinystories.py")
    parser.add_argument("--out-dir", default="Data/tinystories")
    parser.add_argument("--version", choices=["v2", "v1"], default="v2")
    parser.add_argument("--train-mb", type=float, default=200.0)
    parser.add_argument("--valid-mb", type=float, default=0.0)
    parser.add_argument("--delimiter", default="<EOS>")
    args = parser.parse_args()

    train_file, valid_file = VERSION_FILES[args.version]
    out_dir = Path(args.out_dir)

    print(f"Downloading TinyStories ({args.version}) into {out_dir}")
    print(f"Train slice: {args.train_mb} MB | Valid slice: {'full' if args.valid_mb <= 0 else f'{args.valid_mb} MB'} | Delimiter: {args.delimiter}")

    download_and_write_stories(
        f"{HF_BASE}/{valid_file}",
        out_dir / "valid.txt",
        max_mb=args.valid_mb,
        delimiter=args.delimiter,
    )
    download_and_write_stories(
        f"{HF_BASE}/{train_file}",
        out_dir / "train.txt",
        max_mb=args.train_mb,
        delimiter=args.delimiter,
    )


if __name__ == "__main__":
    main()
