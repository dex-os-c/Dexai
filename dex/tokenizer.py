import argparse
import heapq
import json
import re
import struct
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

TOKENIZER_FORMAT = "dex-bpe-v1"
DEFAULT_VOCAB_SIZE = 32_000
DEFAULT_SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>"]
MAX_CHUNK_CACHE = 100_000
_ASCII_PRETOK_RE = re.compile(
    r" ?[A-Za-z]+| ?[0-9]+| ?_+| ?[^A-Za-z0-9_\s]+|\s+(?= \S)|\s+"
)


def _char_kind(ch: str) -> str:
    if ch.isspace():
        return "space"
    if ch == "_":
        return "underscore"
    cat = unicodedata.category(ch)
    if cat[0] in ("L", "M") or ch in ("\u200c", "\u200d"):
        return "word"
    if cat[0] == "N":
        return "number"
    return "punct"


def pretokenize(text: str) -> List[str]:
    n = len(text)
    if n == 0:
        return []
    if text.isascii():
        return _ASCII_PRETOK_RE.findall(text)

    kinds = [_char_kind(ch) for ch in text]
    chunks: List[str] = []
    i = 0

    while i < n:
        if text[i] == " " and i + 1 < n and kinds[i + 1] != "space":
            start = i
            target_kind = kinds[i + 1]
            i += 2
            while i < n and kinds[i] == target_kind:
                i += 1
            chunks.append(text[start:i])
            continue

        start = i
        kind = kinds[i]
        i += 1
        while i < n and kinds[i] == kind:
            i += 1

        if kind == "space" and i - start > 1 and i < n and text[i - 1] == " ":
            i -= 1

        chunks.append(text[start:i])

    return chunks


def _merge_ids(seq: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    a, b = pair
    out: List[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, special_tokens: Optional[Sequence[str]] = None):
        raw_specials = DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens
        self.special_tokens: List[str] = list(dict.fromkeys(raw_specials))
        self.merges: dict[Tuple[int, int], int] = {}
        self.vocab: List[bytes] = []
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        self._special_re: Optional[re.Pattern] = None
        self._chunk_cache: dict[bytes, List[int]] = {}
        self._reset_base()

    def _compile_special_re(self) -> None:
        if self.special_tokens:
            ordered = sorted(self.special_tokens, key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in ordered) + ")")
        else:
            self._special_re = None

    def _reset_base(self) -> None:
        self.merges = {}
        self.vocab = [bytes([i]) for i in range(256)]
        self._chunk_cache.clear()
        self._assign_specials()

    def _assign_specials(self) -> None:
        self.special_to_id = {}
        self.id_to_special = {}
        next_id = len(self.vocab)
        for tok in self.special_tokens:
            self.special_to_id[tok] = next_id
            self.id_to_special[next_id] = tok
            next_id += 1
        self._compile_special_re()

    def _split_specials(self, text: str) -> List[Tuple[bool, str]]:
        if self._special_re is None or not text:
            return [(False, text)] if text else []
        parts = self._special_re.split(text)
        out: List[Tuple[bool, str]] = []
        for part in parts:
            if not part:
                continue
            out.append((part in self.special_to_id, part))
        return out

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.id_to_special)

    def _update_word_counts(self, word_counts: Counter, text: str) -> None:
        for is_special, seg in self._split_specials(text):
            if not is_special:
                word_counts.update(pretokenize(seg))

    def _train_from_word_counts(
        self,
        word_counts: Counter,
        vocab_size: int,
        min_freq: int,
        progress_every: int = 0,
    ) -> None:
        min_vocab = 256 + len(self.special_tokens)
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size must be at least {min_vocab} (256 bytes + {len(self.special_tokens)} special tokens)"
            )
        if min_freq < 1:
            raise ValueError("min_freq must be >= 1")

        self._reset_base()
        num_merges = vocab_size - min_vocab

        word_seqs: List[List[int]] = []
        word_weights: List[int] = []
        pair_counts: dict[Tuple[int, int], int] = defaultdict(int)
        pair_words: dict[Tuple[int, int], set[int]] = defaultdict(set)

        for chunk, weight in word_counts.items():
            seq = list(chunk.encode("utf-8"))
            if len(seq) < 2:
                continue
            wid = len(word_seqs)
            word_seqs.append(seq)
            word_weights.append(weight)
            for pair, cnt in Counter(zip(seq, seq[1:])).items():
                pair_counts[pair] += cnt * weight
                pair_words[pair].add(wid)

        heap: List[Tuple[int, Tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_freq
        ]
        heapq.heapify(heap)

        for step in range(num_merges):
            best_pair: Optional[Tuple[int, int]] = None
            while heap:
                neg_cnt, pair = heapq.heappop(heap)
                cur = pair_counts.get(pair, 0)
                if cur == -neg_cnt and cur >= min_freq:
                    best_pair = pair
                    break
            if best_pair is None:
                break

            new_id = 256 + step
            self.merges[best_pair] = new_id
            self.vocab.append(self.vocab[best_pair[0]] + self.vocab[best_pair[1]])

            affected = pair_words.pop(best_pair, set())
            pair_counts.pop(best_pair, None)
            changed_pairs: set[Tuple[int, int]] = set()

            for wid in affected:
                seq = word_seqs[wid]
                weight = word_weights[wid]
                old_counts = Counter(zip(seq, seq[1:]))
                new_seq = _merge_ids(seq, best_pair, new_id)
                if len(new_seq) == len(seq):
                    continue
                word_seqs[wid] = new_seq
                new_counts = Counter(zip(new_seq, new_seq[1:]))

                for pair, cnt in old_counts.items():
                    if pair == best_pair:
                        continue
                    rem = pair_counts.get(pair, 0) - cnt * weight
                    if rem <= 0:
                        pair_counts.pop(pair, None)
                    else:
                        pair_counts[pair] = rem
                        changed_pairs.add(pair)
                    if pair not in new_counts:
                        wset = pair_words.get(pair)
                        if wset is not None:
                            wset.discard(wid)
                            if not wset:
                                pair_words.pop(pair, None)

                for pair, cnt in new_counts.items():
                    pair_counts[pair] = pair_counts.get(pair, 0) + cnt * weight
                    pair_words[pair].add(wid)
                    changed_pairs.add(pair)

            for pair in changed_pairs:
                cnt = pair_counts.get(pair, 0)
                if cnt >= min_freq:
                    heapq.heappush(heap, (-cnt, pair))

            if progress_every > 0 and (step + 1) % progress_every == 0:
                print(f"merged {step + 1}/{num_merges} (vocab={256 + step + 1})")

        self._assign_specials()

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        min_freq: int = 2,
        progress_every: int = 0,
    ) -> None:
        word_counts: Counter = Counter()
        for text in texts:
            self._update_word_counts(word_counts, text)
        self._train_from_word_counts(word_counts, vocab_size, min_freq, progress_every)

    def train_files(
        self,
        paths: Sequence[Path],
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        min_freq: int = 2,
        progress_every: int = 0,
    ) -> None:
        t0 = time.time()
        word_counts: Counter = Counter()
        for path in paths:
            with Path(path).open("r", encoding="utf-8") as f:
                for line in f:
                    self._update_word_counts(word_counts, line)
        if progress_every > 0:
            print(f"counted {len(word_counts):,} unique chunks in {time.time() - t0:.1f}s")
        self._train_from_word_counts(word_counts, vocab_size, min_freq, progress_every)

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        cached = self._chunk_cache.get(chunk_bytes)
        if cached is not None:
            return cached

        tokens = list(chunk_bytes)
        merges = self.merges
        while len(tokens) >= 2:
            best_pair: Optional[Tuple[int, int]] = None
            best_rank = float("inf")
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            tokens = _merge_ids(tokens, best_pair, int(best_rank))

        if len(self._chunk_cache) >= MAX_CHUNK_CACHE:
            self._chunk_cache.clear()
        self._chunk_cache[chunk_bytes] = tokens
        return tokens

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos and "<BOS>" in self.special_to_id:
            ids.append(self.special_to_id["<BOS>"])
        for is_special, seg in self._split_specials(text):
            if is_special:
                ids.append(self.special_to_id[seg])
            else:
                for chunk in pretokenize(seg):
                    ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        if add_eos and "<EOS>" in self.special_to_id:
            ids.append(self.special_to_id["<EOS>"])
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        parts: List[bytes] = []
        vocab_len = len(self.vocab)
        for idx in token_ids:
            idx_int = int(idx)
            if idx_int in self.id_to_special:
                if not skip_special_tokens:
                    parts.append(self.id_to_special[idx_int].encode("utf-8"))
                continue
            if 0 <= idx_int < vocab_len:
                parts.append(self.vocab[idx_int])
            else:
                raise ValueError(f"token ID {idx_int} out of range for vocab_size={self.vocab_size}")
        return b"".join(parts).decode("utf-8", errors="replace")

    def encode_file_to_u32(
        self,
        src_path: Path,
        dst_path: Path,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> int:
        dst_path = Path(dst_path)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        with Path(src_path).open("r", encoding="utf-8") as fin, dst_path.open("wb") as fout:
            buf: List[int] = []
            for line in fin:
                buf.extend(self.encode(line, add_bos=add_bos, add_eos=add_eos))
                if len(buf) >= 65_536:
                    fout.write(struct.pack(f"<{len(buf)}I", *buf))
                    total += len(buf)
                    buf.clear()
            if buf:
                fout.write(struct.pack(f"<{len(buf)}I", *buf))
                total += len(buf)
        return total

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered_merges = sorted(self.merges.items(), key=lambda item: item[1])
        ordered_specials = sorted(self.id_to_special.items())
        data = {
            "format": TOKENIZER_FORMAT,
            "vocab_size": self.vocab_size,
            "special_tokens": [[idx, tok] for idx, tok in ordered_specials],
            "merges": [[a, b, new_id] for (a, b), new_id in ordered_merges],
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != TOKENIZER_FORMAT:
            raise ValueError(f"unsupported tokenizer format: {data.get('format')!r}")

        tok = cls(special_tokens=[])
        tok.merges = {}
        tok.vocab = [bytes([i]) for i in range(256)]
        for a, b, new_id in sorted(data["merges"], key=lambda item: item[2]):
            if new_id != len(tok.vocab):
                raise ValueError(f"non-contiguous merge id {new_id}, expected {len(tok.vocab)}")
            if a >= new_id or b >= new_id:
                raise ValueError(f"invalid merge ({a}, {b}) -> {new_id}")
            tok.merges[(int(a), int(b))] = int(new_id)
            tok.vocab.append(tok.vocab[int(a)] + tok.vocab[int(b)])

        tok.special_tokens = []
        tok.special_to_id = {}
        tok.id_to_special = {}
        for idx, name in sorted(data["special_tokens"], key=lambda item: item[0]):
            idx_int = int(idx)
            tok.special_tokens.append(name)
            tok.special_to_id[name] = idx_int
            tok.id_to_special[idx_int] = name

        tok._compile_special_re()
        tok._chunk_cache.clear()
        return tok


def main() -> None:
    parser = argparse.ArgumentParser(prog="tokenizer.py")
    sub = parser.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--data", nargs="+", required=True)
    tr.add_argument("--out", default="dex_tok_8k.json")
    tr.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    tr.add_argument("--min-freq", type=int, default=2)
    tr.add_argument("--progress-every", type=int, default=1000)

    enc = sub.add_parser("encode")
    enc.add_argument("--tokenizer", required=True)
    enc.add_argument("--data", required=True)
    enc.add_argument("--out", required=True)
    enc.add_argument("--add-bos", action="store_true")
    enc.add_argument("--add-eos", action="store_true")

    chk = sub.add_parser("test")
    chk.add_argument("--tokenizer", required=True)
    chk.add_argument("--text", default="Once upon a time.<EOS>\nவணக்கம் தமிழ்! नमस्ते हिंदी!")

    args = parser.parse_args()
    if args.cmd == "train":
        tok = BPETokenizer()
        paths = [Path(p) for p in args.data]
        tok.train_files(paths, vocab_size=args.vocab_size, min_freq=args.min_freq, progress_every=args.progress_every)
        tok.save(Path(args.out))
        print(f"Saved tokenizer to {args.out} (vocab_size={tok.vocab_size}, merges={len(tok.merges)})")
    elif args.cmd == "encode":
        tok = BPETokenizer.load(Path(args.tokenizer))
        n = tok.encode_file_to_u32(Path(args.data), Path(args.out), add_bos=args.add_bos, add_eos=args.add_eos)
        print(f"Encoded {args.data} -> {args.out} ({n:,} uint32 tokens)")
    elif args.cmd == "test":
        tok = BPETokenizer.load(Path(args.tokenizer))
        ids = tok.encode(args.text)
        decoded = tok.decode(ids, skip_special_tokens=False)
        assert decoded == args.text, f"round-trip mismatch: {decoded!r} != {args.text!r}"
        print(f"OK | vocab_size={tok.vocab_size} | tokens={len(ids)} | text={args.text!r}")


if __name__ == "__main__":
    main()
