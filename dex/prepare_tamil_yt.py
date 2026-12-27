import argparse
import html
import random
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".opus", ".ogg", ".webm", ".flac", ".aac", ".mp4"}
TIMESTAMP_RE = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}\.\d{3}")
SHORT_TS_RE = re.compile(r"^\d{2}:\d{2}\.\d{3}\s*-->\s*\d{2}:\d{2}\.\d{3}")
TAG_RE = re.compile(r"<[^>]+>")
BRACKET_NOISE_RE = re.compile(r"\[[^\]]{1,40}\]")
SPEAKER_MARK_RE = re.compile(r">{2,}")
ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTINEWLINE_RE = re.compile(r"\n{3,}")
CHAR_LOOP_RE = re.compile(r"(.{1,5})\1{3,}")
TAMIL_WORD_RE = re.compile(r"[\u0B80-\u0BFF]+")


def _has_word_loop(line: str, max_consec: int = 3) -> bool:
    words = line.split()
    if not words:
        return True
    streak = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            streak += 1
            if streak >= max_consec:
                return True
        else:
            streak = 1
    if len(words) >= 6 and len(set(words)) <= max(2, len(words) // 4):
        return True
    return False


def _is_garbled_script_line(line: str) -> bool:
    bad = 0
    total = 0
    for ch in line:
        if ch.isspace():
            continue
        cp = ord(ch)
        total += 1
        is_tamil = 0x0B80 <= cp <= 0x0BFF
        is_ascii = cp < 128
        is_common_punct = ch in "“”‘’–—…₹•"
        if not (is_tamil or is_ascii or is_common_punct):
            bad += 1
    return total > 0 and (bad / total) > 0.35


def _clean_line_loops(line: str) -> str:
    if not any(ch.isalnum() or (0x0B80 <= ord(ch) <= 0x0BFF) for ch in line):
        return ""
    if _has_word_loop(line) or _is_garbled_script_line(line):
        return ""
    kept_words: List[str] = []
    for w in line.split():
        if len(w) >= 8 and CHAR_LOOP_RE.search(w):
            return ""
        kept_words.append(w)
    return " ".join(kept_words).strip()


def normalize_tamil_text(text: str) -> str:
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = ZERO_WIDTH_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = TAG_RE.sub("", text)
    text = BRACKET_NOISE_RE.sub(" ", text)
    text = SPEAKER_MARK_RE.sub(" ", text)
    text = URL_RE.sub("", text)

    cleaned_lines: List[str] = []
    for raw_line in text.split("\n"):
        line = MULTISPACE_RE.sub(" ", raw_line).strip()
        if not line:
            continue
        line = _clean_line_loops(line)
        if not line:
            continue
        if cleaned_lines and cleaned_lines[-1] == line:
            continue
        cleaned_lines.append(line)

    out = "\n".join(cleaned_lines)
    return MULTINEWLINE_RE.sub("\n\n", out).strip()


def _make_tanglish_converter():
    cache = {}
    try:
        from ai4bharat.transliteration import XlitEngine
        engine = XlitEngine("ta", beam_width=4, rescore=True)
        print("Using AI4Bharat IndicXlit for natural Tanglish transliteration.", flush=True)

        def convert_word(word: str) -> str:
            if word in cache:
                return cache[word]
            res = engine.translit_word(word, topk=1)
            if isinstance(res, dict):
                cands = res.get("ta") or []
                out = cands[0] if cands else word
            elif isinstance(res, list):
                out = res[0] if res else word
            else:
                out = str(res)
            cache[word] = out
            return out

        return convert_word
    except Exception as exc:
        print(f"IndicXlit unavailable ({exc}); trying indic-transliteration fallback.", flush=True)

    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    print("Using indic-transliteration (ITRANS simplified) for Tanglish.", flush=True)

    def convert_word(word: str) -> str:
        if word in cache:
            return cache[word]
        out = transliterate(word, sanscript.TAMIL, sanscript.ITRANS)
        out = out.replace("~", "").replace("^", "").replace(".", "")
        out = out.lower()
        cache[word] = out
        return out

    return convert_word


def tamil_to_tanglish(text: str, convert_word) -> str:
    parts = []
    for line in text.split("\n"):
        if line.strip() == "<EOS>":
            parts.append(line)
            continue
        parts.append(TAMIL_WORD_RE.sub(lambda m: convert_word(m.group(0)), line))
    return "\n".join(parts)


def write_tanglish_splits(out_dir: Path) -> None:
    convert_word = _make_tanglish_converter()
    for src_name, dst_name in [
        ("tamil_train.txt", "tanglish_train.txt"),
        ("tamil_valid.txt", "tanglish_valid.txt"),
    ]:
        src = out_dir / src_name
        if not src.exists():
            continue
        raw = src.read_text(encoding="utf-8")
        converted = tamil_to_tanglish(raw, convert_word)
        dst = out_dir / dst_name
        dst.write_text(converted, encoding="utf-8")
        print(f"Wrote Tanglish split {dst} ({len(converted.encode('utf-8'))/(1024*1024):.2f} MB)", flush=True)
        print(f"  preview: {converted[:220]!r}", flush=True)


def clean_vtt_content(vtt_text: str) -> str:
    lines: List[str] = []
    prev_norm = ""

    for raw in vtt_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        s = raw.strip()
        if not s:
            continue
        if s.startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE", "REGION")):
            continue
        if TIMESTAMP_RE.match(s) or SHORT_TS_RE.match(s):
            continue
        if s.isdigit():
            continue

        s = html.unescape(s)
        s = ZERO_WIDTH_RE.sub("", s)
        s = TAG_RE.sub("", s)
        s = BRACKET_NOISE_RE.sub(" ", s)
        s = SPEAKER_MARK_RE.sub(" ", s)
        s = URL_RE.sub("", s)
        s = unicodedata.normalize("NFC", s)
        s = MULTISPACE_RE.sub(" ", s).strip()
        if not s:
            continue

        if s == prev_norm:
            continue
        if lines and s.startswith(prev_norm):
            lines[-1] = s
            prev_norm = s
            continue
        if prev_norm and prev_norm.startswith(s):
            continue

        lines.append(s)
        prev_norm = s

    return "\n".join(lines).strip()


def write_splits(
    docs: Sequence[str],
    out_dir: Path,
    val_ratio: float = 0.05,
    delimiter: str = "<EOS>",
    min_chars: int = 100,
    seed: int = 42,
    join_lines: bool = False,
) -> Tuple[int, int, int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    for x in docs:
        d = normalize_tamil_text(x)
        if join_lines and d:
            d = MULTISPACE_RE.sub(" ", d.replace("\n", " ")).strip()
        if len(d) >= min_chars:
            kept.append(d)
    if not kept:
        raise ValueError("no cleaned transcripts remained after filtering")

    rng = random.Random(seed)
    rng.shuffle(kept)

    if len(kept) >= 2 and val_ratio > 0:
        n_val = max(1, int(round(len(kept) * val_ratio)))
        n_val = min(n_val, len(kept) - 1)
    else:
        n_val = 0

    val_docs = kept[:n_val]
    train_docs = kept[n_val:] if n_val > 0 else kept

    train_path = out_dir / "tamil_train.txt"
    val_path = out_dir / "tamil_valid.txt"

    train_bytes = 0
    with train_path.open("w", encoding="utf-8") as f:
        for doc in train_docs:
            block = f"{doc}\n{delimiter}\n"
            f.write(block)
            train_bytes += len(block.encode("utf-8"))

    val_bytes = 0
    with val_path.open("w", encoding="utf-8") as f:
        for doc in (val_docs if val_docs else train_docs[:1]):
            block = f"{doc}\n{delimiter}\n"
            f.write(block)
            val_bytes += len(block.encode("utf-8"))

    print(
        f"Wrote {train_path}: {len(train_docs)} videos, {train_bytes / (1024*1024):.2f} MB\n"
        f"Wrote {val_path}: {len(val_docs) if val_docs else 1} videos, {val_bytes / (1024*1024):.2f} MB"
    )
    return len(train_docs), train_bytes, len(val_docs), val_bytes


def _cookie_args(cookies_file: Optional[Path]) -> List[str]:
    if cookies_file is None:
        return []
    if not cookies_file.is_file():
        raise FileNotFoundError(f"cookies file not found: {cookies_file}")
    return ["--cookies", str(cookies_file)]


def download_audio_with_ytdlp(
    urls: Sequence[str],
    audio_dir: Path,
    cookies_file: Optional[Path] = None,
) -> List[Path]:
    if shutil.which("yt-dlp") is None:
        raise RuntimeError("yt-dlp not found. Install with: pip install yt-dlp")
    audio_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        *_cookie_args(cookies_file),
        "-f",
        "bestaudio/best",
        "--ignore-errors",
        "--no-overwrites",
        "-o",
        str(audio_dir / "%(id)s.%(ext)s"),
        *urls,
    ]
    subprocess.run(cmd, check=False)
    return sorted(p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)


def _decode_audio_ffmpeg(audio_path: Path, sample_rate: int = 16000):
    import numpy as np

    if shutil.which("ffmpeg") is None:
        return str(audio_path)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[-300:]
        raise RuntimeError(f"ffmpeg failed on {audio_path.name}: {err}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _make_fw_runner(
    model_name: str,
    device: str,
    compute_type: str,
    batch_size: int,
    use_batched: bool,
):
    from faster_whisper import WhisperModel

    mode = f"batched(batch_size={batch_size})" if use_batched and batch_size > 1 else "accurate-sequential"
    print(
        f"Loading faster-whisper model={model_name} device={device} "
        f"compute_type={compute_type} mode={mode}",
        flush=True,
    )
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    batched = None
    if use_batched and batch_size > 1:
        try:
            from faster_whisper import BatchedInferencePipeline
            batched = BatchedInferencePipeline(model=model)
            print(f"Enabled BatchedInferencePipeline (batch_size={batch_size}).", flush=True)
        except ImportError:
            print("BatchedInferencePipeline unavailable; falling back to sequential transcribe.", flush=True)
    return model, batched


def _run_fw_one(model, batched, audio_input, language: str, beam_size: int, batch_size: int):
    lang_arg = language if language != "auto" else None
    common = {
        "language": lang_arg,
        "beam_size": beam_size,
        "repetition_penalty": 1.2,
        "no_repeat_ngram_size": 3,
        "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        "compression_ratio_threshold": 2.2,
        "log_prob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "condition_on_previous_text": False,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
    }
    if batched is not None:
        segments, info = batched.transcribe(
            audio_input,
            language=lang_arg,
            batch_size=batch_size,
            beam_size=beam_size,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            compression_ratio_threshold=2.2,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            condition_on_previous_text=False,
        )
    else:
        segments, info = model.transcribe(
            audio_input,
            best_of=max(1, beam_size),
            **common,
        )
    lines = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
    return normalize_tamil_text("\n".join(lines)), info


def transcribe_faster_whisper(
    audio_files: Sequence[Path],
    model_name: str,
    device: str,
    compute_type: str,
    language: str,
    beam_size: int,
    batch_size: int,
    use_batched: bool,
    overwrite: bool,
    delete_audio: bool,
    transcripts_dir: Optional[Path] = None,
) -> List[str]:
    from concurrent.futures import ThreadPoolExecutor
    import time

    if transcripts_dir is not None:
        transcripts_dir.mkdir(parents=True, exist_ok=True)

    docs: List[str] = []
    pending: List[Path] = []
    skipped = 0
    for audio_path in audio_files:
        if transcripts_dir is not None and not overwrite:
            out_txt = transcripts_dir / f"{audio_path.stem}.txt"
            if out_txt.exists() and out_txt.stat().st_size > 0:
                docs.append(out_txt.read_text(encoding="utf-8", errors="replace"))
                skipped += 1
                continue
        pending.append(audio_path)

    if skipped:
        print(f"Resuming: skipped {skipped} already-transcribed video(s).", flush=True)
    if not pending:
        return docs

    model, batched = _make_fw_runner(model_name, device, compute_type, batch_size, use_batched)
    t_all = time.time()
    printed_preview = False

    with ThreadPoolExecutor(max_workers=2) as pool:
        next_fut = pool.submit(_decode_audio_ffmpeg, pending[0])
        for idx, audio_path in enumerate(pending):
            cur_fut = next_fut
            if idx + 1 < len(pending):
                next_fut = pool.submit(_decode_audio_ffmpeg, pending[idx + 1])
            else:
                next_fut = None

            t0 = time.time()
            print(f"[{skipped + idx + 1}/{len(audio_files)}] Transcribing {audio_path.name}...", flush=True)
            try:
                audio_input = cur_fut.result()
                text, info = _run_fw_one(model, batched, audio_input, language, beam_size, batch_size)
            except Exception as exc:
                print(f"  skipped (error: {exc})", flush=True)
                continue
            finally:
                cur_fut = None

            if text:
                docs.append(text)
                if transcripts_dir is not None:
                    (transcripts_dir / f"{audio_path.stem}.txt").write_text(text + "\n", encoding="utf-8")
                if not printed_preview:
                    print(f"  preview: {text[:240]!r}", flush=True)
                    printed_preview = True
            dt = time.time() - t0
            speed = info.duration / max(dt, 1e-4)
            print(
                f"  done ({info.language}, {info.duration:.0f}s audio in {dt:.1f}s = {speed:.1f}x realtime, {len(text)} chars)",
                flush=True,
            )
            if delete_audio:
                try:
                    audio_path.unlink()
                except OSError:
                    pass

    print(f"Batch finished in {(time.time() - t_all)/60:.1f} min ({len(docs)} transcripts total).", flush=True)
    return docs


def transcribe_transformers(
    audio_files: Sequence[Path],
    model_name: str,
    language: str,
    beam_size: int,
    batch_size: int,
    overwrite: bool,
    delete_audio: bool,
    transcripts_dir: Optional[Path] = None,
) -> List[str]:
    import time
    import torch
    from transformers import pipeline

    if transcripts_dir is not None:
        transcripts_dir.mkdir(parents=True, exist_ok=True)

    docs: List[str] = []
    pending: List[Path] = []
    skipped = 0
    for audio_path in audio_files:
        if transcripts_dir is not None and not overwrite:
            out_txt = transcripts_dir / f"{audio_path.stem}.txt"
            if out_txt.exists() and out_txt.stat().st_size > 0:
                docs.append(out_txt.read_text(encoding="utf-8", errors="replace"))
                skipped += 1
                continue
        pending.append(audio_path)

    if skipped:
        print(f"Resuming: skipped {skipped} already-transcribed video(s).", flush=True)
    if not pending:
        return docs

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    print(f"Loading transformers ASR pipeline model={model_name} device={device} dtype={dtype} batch_size={batch_size} beam_size={beam_size}", flush=True)
    try:
        asr = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            chunk_length_s=30,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )
    except TypeError:
        asr = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            chunk_length_s=30,
            batch_size=batch_size,
            device=device,
            torch_dtype=dtype,
        )
    gen_kwargs = {
        "task": "transcribe",
        "num_beams": max(1, beam_size),
        "repetition_penalty": 1.2,
        "no_repeat_ngram_size": 3,
        "do_sample": False,
    }
    if language != "auto":
        gen_kwargs["language"] = language
        try:
            asr.model.config.forced_decoder_ids = asr.tokenizer.get_decoder_prompt_ids(
                language=language, task="transcribe"
            )
        except Exception:
            pass

    printed_preview = False
    for idx, audio_path in enumerate(pending):
        t0 = time.time()
        print(f"[{skipped + idx + 1}/{len(audio_files)}] Transcribing {audio_path.name}...", flush=True)
        try:
            audio_input = _decode_audio_ffmpeg(audio_path)

            def make_inp():
                if not isinstance(audio_input, str):
                    return {"raw": audio_input, "sampling_rate": 16000}
                return audio_input

            try:
                result = asr(make_inp(), generate_kwargs=gen_kwargs)
            except Exception as inner:
                if "language" in gen_kwargs:
                    print(f"  retrying without language kwarg ({inner})", flush=True)
                    fallback_kwargs = {k: v for k, v in gen_kwargs.items() if k not in ("language", "task")}
                    result = asr(make_inp(), generate_kwargs=fallback_kwargs)
                else:
                    raise
        except Exception as exc:
            print(f"  skipped (error: {exc})", flush=True)
            continue

        text = normalize_tamil_text(result.get("text", ""))
        if text:
            docs.append(text)
            if transcripts_dir is not None:
                (transcripts_dir / f"{audio_path.stem}.txt").write_text(text + "\n", encoding="utf-8")
            if not printed_preview:
                print(f"  preview: {text[:240]!r}", flush=True)
                printed_preview = True
        print(f"  done in {time.time() - t0:.1f}s ({len(text)} chars)", flush=True)
        if delete_audio:
            try:
                audio_path.unlink()
            except OSError:
                pass

    return docs


def load_urls(urls: Sequence[str], url_file: Optional[Path]) -> List[str]:
    out = list(urls)
    if url_file is not None:
        for line in url_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out


def expand_urls_to_videos(
    urls: Sequence[str],
    cookies_file: Optional[Path] = None,
) -> List[Tuple[str, str]]:
    if shutil.which("yt-dlp") is None:
        raise RuntimeError("yt-dlp not found. Install with: pip install yt-dlp")
    cookie_opts = _cookie_args(cookies_file)
    entries: List[Tuple[str, str]] = []
    seen = set()
    for url in urls:
        res = subprocess.run(
            ["yt-dlp", *cookie_opts, "--flat-playlist", "--ignore-errors", "--print", "%(id)s\t%(url)s", url],
            capture_output=True,
            text=True,
            check=False,
        )
        found_any = False
        for line in res.stdout.splitlines():
            parts = line.strip().split("\t", 1)
            if len(parts) != 2 or not parts[0]:
                continue
            vid_id, vid_url = parts[0].strip(), parts[1].strip()
            if not vid_url.startswith("http"):
                vid_url = f"https://www.youtube.com/watch?v={vid_id}"
            if vid_id not in seen:
                seen.add(vid_id)
                entries.append((vid_id, vid_url))
                found_any = True
        if not found_any and url not in seen:
            seen.add(url)
            entries.append(("", url))
    return entries


def download_single_audio(
    vid_url: str,
    audio_dir: Path,
    cookies_file: Optional[Path] = None,
) -> Optional[Path]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in audio_dir.iterdir() if p.is_file()}
    cmd = [
        "yt-dlp",
        *_cookie_args(cookies_file),
        "-f",
        "bestaudio/best",
        "--ignore-errors",
        "--no-playlist",
        "--no-overwrites",
        "-o",
        str(audio_dir / "%(id)s.%(ext)s"),
        vid_url,
    ]
    subprocess.run(cmd, check=False)
    candidates = sorted(
        p for p in audio_dir.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS and p.name not in before
    )
    return candidates[-1] if candidates else None


def transcribe_video_stream(
    entries: Sequence[Tuple[str, str]],
    audio_dir: Path,
    transcripts_dir: Path,
    backend: str,
    model_name: str,
    device: str,
    compute_type: str,
    language: str,
    beam_size: int,
    batch_size: int,
    delete_audio: bool,
    max_videos: int,
    cookies_file: Optional[Path] = None,
) -> List[str]:
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    fw_model = None
    fw_batched = None
    tf_asr = None
    gen_kwargs = {"language": language, "task": "transcribe"} if language != "auto" else {"task": "transcribe"}

    def ensure_model():
        nonlocal fw_model, fw_batched, tf_asr
        if backend == "faster-whisper" and fw_model is None:
            fw_model, fw_batched = _make_fw_runner(model_name, device, compute_type, batch_size, False)
        elif backend == "transformers" and tf_asr is None:
            import torch
            from transformers import pipeline
            dev = 0 if torch.cuda.is_available() else -1
            dt = torch.float16 if torch.cuda.is_available() else torch.float32
            print(f"Loading transformers ASR pipeline model={model_name} device={dev} dtype={dt}", flush=True)
            tf_asr = pipeline(
                "automatic-speech-recognition",
                model=model_name,
                chunk_length_s=30,
                batch_size=batch_size,
                device=dev,
                torch_dtype=dt,
            )

    total = len(entries) if max_videos <= 0 else min(len(entries), max_videos)
    processed = 0
    skipped = 0

    for idx, (vid_id, vid_url) in enumerate(entries[:total], start=1):
        if vid_id:
            out_txt = transcripts_dir / f"{vid_id}.txt"
            if out_txt.exists() and out_txt.stat().st_size > 0:
                skipped += 1
                continue

        print(f"[{idx}/{total}] Downloading {vid_url}...", flush=True)
        audio_path = download_single_audio(vid_url, audio_dir, cookies_file=cookies_file)
        if audio_path is None:
            print(f"  skipped (no audio downloaded)", flush=True)
            continue

        out_txt = transcripts_dir / f"{audio_path.stem}.txt"
        if out_txt.exists() and out_txt.stat().st_size > 0:
            skipped += 1
            if delete_audio:
                try:
                    audio_path.unlink()
                except OSError:
                    pass
            continue

        ensure_model()
        print(f"[{idx}/{total}] Transcribing {audio_path.name}...", flush=True)
        if backend == "faster-whisper":
            try:
                audio_input = _decode_audio_ffmpeg(audio_path)
                text, info = _run_fw_one(fw_model, fw_batched, audio_input, language, beam_size, batch_size)
                print(f"  done ({info.language}, {info.duration:.0f}s, {len(text)} chars)", flush=True)
            except Exception as exc:
                print(f"  skipped (error: {exc})", flush=True)
                text = ""
        else:
            result = tf_asr(str(audio_path), generate_kwargs=gen_kwargs)
            text = normalize_tamil_text(result.get("text", ""))
            print(f"  done ({len(text)} chars)", flush=True)

        if text:
            out_txt.write_text(text + "\n", encoding="utf-8")
            processed += 1

        if delete_audio:
            try:
                audio_path.unlink()
            except OSError:
                pass

    print(f"Finished stream: transcribed={processed}, skipped_existing={skipped}, total_target={total}", flush=True)
    return [p.read_text(encoding="utf-8", errors="replace") for p in sorted(transcripts_dir.glob("*.txt"))]


def cmd_transcribe(args: argparse.Namespace) -> None:
    audio_dir = Path(args.audio_dir)
    transcripts_dir = Path(args.transcripts_dir) if args.transcripts_dir else Path("tamil_transcripts")
    cookies_file = Path(args.cookies) if args.cookies else None
    if cookies_file is not None:
        _cookie_args(cookies_file)
    urls = load_urls(args.urls, Path(args.url_file) if args.url_file else None)
    if urls:
        entries = expand_urls_to_videos(urls, cookies_file=cookies_file)
        print(f"Found {len(entries)} video(s) from provided URL(s).", flush=True)
        docs = transcribe_video_stream(
            entries,
            audio_dir=audio_dir,
            transcripts_dir=transcripts_dir,
            backend=args.backend,
            model_name=args.model,
            device=args.device,
            compute_type=args.compute_type,
            language=args.language,
            beam_size=args.beam_size,
            batch_size=args.batch_size,
            delete_audio=args.delete_audio,
            max_videos=args.max_videos,
            cookies_file=cookies_file,
        )
    else:
        audio_files = sorted(
            p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        ) if audio_dir.exists() else []
        if not audio_files:
            raise ValueError(f"no audio files found in {audio_dir} and no --urls/--url-file passed")
        if args.max_videos > 0:
            audio_files = audio_files[:args.max_videos]
        if args.backend == "faster-whisper":
            docs = transcribe_faster_whisper(
                audio_files,
                model_name=args.model,
                device=args.device,
                compute_type=args.compute_type,
                language=args.language,
                beam_size=args.beam_size,
                batch_size=args.batch_size,
                use_batched=args.batched,
                overwrite=args.overwrite,
                delete_audio=args.delete_audio,
                transcripts_dir=transcripts_dir,
            )
        else:
            docs = transcribe_transformers(
                audio_files,
                model_name=args.model,
                language=args.language,
                beam_size=args.beam_size,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
                delete_audio=args.delete_audio,
                transcripts_dir=transcripts_dir,
            )

    write_splits(
        docs,
        Path(args.out_dir),
        val_ratio=args.val_ratio,
        delimiter=args.delimiter,
        min_chars=args.min_chars,
        seed=args.seed,
    )
    if args.tanglish:
        write_tanglish_splits(Path(args.out_dir))


def cmd_clean_vtt(args: argparse.Namespace) -> None:
    vtt_dir = Path(args.vtt_dir)
    vtt_files = sorted(vtt_dir.glob("*.vtt"))
    if not vtt_files:
        raise ValueError(f"no .vtt files found in {vtt_dir}")
    docs = [clean_vtt_content(p.read_text(encoding="utf-8", errors="replace")) for p in vtt_files]
    write_splits(
        docs,
        Path(args.out_dir),
        val_ratio=args.val_ratio,
        delimiter=args.delimiter,
        min_chars=args.min_chars,
        seed=args.seed,
        join_lines=args.join_lines,
    )


def cmd_pack_txt(args: argparse.Namespace) -> None:
    txt_dir = Path(args.txt_dir)
    txt_files = sorted(txt_dir.glob("*.txt"))
    if not txt_files:
        raise ValueError(f"no .txt files found in {txt_dir}")
    docs = [p.read_text(encoding="utf-8", errors="replace") for p in txt_files]
    write_splits(
        docs,
        Path(args.out_dir),
        val_ratio=args.val_ratio,
        delimiter=args.delimiter,
        min_chars=args.min_chars,
        seed=args.seed,
        join_lines=args.join_lines,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="prepare_tamil_yt.py")
    sub = parser.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("transcribe")
    tr.add_argument("--urls", nargs="*", default=[])
    tr.add_argument("--url-file", default=None)
    tr.add_argument("--cookies", default=None)
    tr.add_argument("--audio-dir", default="tamil_audio")
    tr.add_argument("--transcripts-dir", default="tamil_transcripts")
    tr.add_argument("--out-dir", default="data_tamil")
    tr.add_argument("--backend", choices=["faster-whisper", "transformers"], default="faster-whisper")
    tr.add_argument("--model", default="large-v3")
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--compute-type", default="float16")
    tr.add_argument("--language", default="ta")
    tr.add_argument("--beam-size", type=int, default=5)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--batched", action="store_true")
    tr.add_argument("--overwrite", action="store_true")
    tr.add_argument("--tanglish", action="store_true")
    tr.add_argument("--max-videos", type=int, default=0)
    tr.add_argument("--delete-audio", action="store_true")
    tr.add_argument("--val-ratio", type=float, default=0.05)
    tr.add_argument("--delimiter", default="<EOS>")
    tr.add_argument("--min-chars", type=int, default=100)
    tr.add_argument("--seed", type=int, default=42)

    tg = sub.add_parser("to-tanglish")
    tg.add_argument("--out-dir", required=True)

    vtt = sub.add_parser("clean-vtt")
    vtt.add_argument("--vtt-dir", required=True)
    vtt.add_argument("--out-dir", default="data_tamil")
    vtt.add_argument("--val-ratio", type=float, default=0.05)
    vtt.add_argument("--delimiter", default="<EOS>")
    vtt.add_argument("--min-chars", type=int, default=100)
    vtt.add_argument("--seed", type=int, default=42)
    vtt.add_argument("--join-lines", action="store_true")

    pk = sub.add_parser("pack-txt")
    pk.add_argument("--txt-dir", required=True)
    pk.add_argument("--out-dir", default="data_tamil")
    pk.add_argument("--val-ratio", type=float, default=0.05)
    pk.add_argument("--delimiter", default="<EOS>")
    pk.add_argument("--min-chars", type=int, default=100)
    pk.add_argument("--seed", type=int, default=42)
    pk.add_argument("--join-lines", action="store_true")

    args = parser.parse_args()
    if args.cmd == "transcribe":
        cmd_transcribe(args)
    elif args.cmd == "clean-vtt":
        cmd_clean_vtt(args)
    elif args.cmd == "pack-txt":
        cmd_pack_txt(args)
    elif args.cmd == "to-tanglish":
        write_tanglish_splits(Path(args.out_dir))


if __name__ == "__main__":
    main()
