import json
import re
import tempfile
from collections import Counter
from pathlib import Path


def get_stats(tokens: list[int], counts: Counter | None = None) -> Counter:
    """Count every adjacent pair of token IDs (same zip + Counter trick)."""
    if counts is None:
        counts = Counter()
    counts.update(zip(tokens, tokens[1:]))
    return counts


def merge(tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` with `new_id`."""
    merged: list[int] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


class BPETokenizer:
    """Complete Byte-level BPE tokenizer built from scratch (stdlib only)."""

    # Separates letters, digits, underscores, punctuation/symbols, and whitespace
    # so merges stay inside word-like chunks instead of gluing "cat." and "cat!".
    # Every character is matched, so pre-tokenization is 100% lossless.
    PRETOKEN_PATTERN = re.compile(r" ?[^\W\d_]+| ?\d+| ?_+| ?[^\s\w]+|\s+")
    DEFAULT_SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>"]

    def __init__(self, special_tokens: list[str] | None = None):
        self.special_tokens = (
            list(self.DEFAULT_SPECIAL_TOKENS)
            if special_tokens is None
            else list(special_tokens)
        )
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {}
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        self._reset_base_vocab()

    def _reset_base_vocab(self) -> None:
        # Base tokens 0..255 cover every possible UTF-8 byte (no <UNK> ever needed).
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self._assign_special_tokens()

    def _assign_special_tokens(self) -> None:
        self.special_to_id = {}
        self.id_to_special = {}
        next_id = len(self.vocab)
        for tok in self.special_tokens:
            if tok not in self.special_to_id:
                self.special_to_id[tok] = next_id
                self.id_to_special[next_id] = tok
                next_id += 1

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.id_to_special)

    def train(self, text: str, vocab_size: int = 300, min_freq: int = 2) -> None:
        """Learn BPE merge rules from raw training text."""
        min_vocab = 256 + len(dict.fromkeys(self.special_tokens))
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size must be at least {min_vocab} "
                f"(256 bytes + {min_vocab - 256} special tokens)."
            )

        self._reset_base_vocab()
        num_merges = vocab_size - min_vocab

        # Convert each pre-tokenized text chunk into UTF-8 byte IDs (0..255).
        chunks = [list(chunk.encode("utf-8")) for chunk in self.PRETOKEN_PATTERN.findall(text)]

        for i in range(num_merges):
            pairs = Counter()
            for chunk in chunks:
                get_stats(chunk, pairs)

            if not pairs:
                break

            pair, freq = pairs.most_common(1)[0]
            if freq < min_freq:
                break

            new_id = 256 + i
            chunks = [merge(chunk, pair, new_id) for chunk in chunks]
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

        self._assign_special_tokens()

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        tokens = list(chunk_bytes)
        while len(tokens) >= 2:
            pairs = get_stats(tokens)
            # Always apply the earliest learned merge rule (lowest merge ID).
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            tokens = merge(tokens, pair, self.merges[pair])
        return tokens

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode any text into a list of token IDs (lossless, no <UNK>)."""
        ids: list[int] = []
        if add_bos and "<BOS>" in self.special_to_id:
            ids.append(self.special_to_id["<BOS>"])

        for chunk in self.PRETOKEN_PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))

        if add_eos and "<EOS>" in self.special_to_id:
            ids.append(self.special_to_id["<EOS>"])
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode a list of token IDs back into text."""
        parts: list[bytes] = []
        for idx in token_ids:
            if idx in self.id_to_special:
                if not skip_special_tokens:
                    parts.append(self.id_to_special[idx].encode("utf-8"))
                continue
            parts.append(self.vocab[idx])
        return b"".join(parts).decode("utf-8", errors="replace")

    def token_pieces(self, token_ids: list[int]) -> list[str]:
        """Show the readable piece for each token ID (useful for debugging)."""
        pieces: list[str] = []
        for idx in token_ids:
            if idx in self.id_to_special:
                pieces.append(self.id_to_special[idx])
            else:
                pieces.append(self.vocab[idx].decode("utf-8", errors="replace"))
        return pieces

    def save(self, path: str | Path) -> None:
        """Save learned merges and special tokens to a JSON file."""
        ordered_merges = sorted(self.merges.items(), key=lambda item: item[1])
        ordered_specials = sorted(self.id_to_special.items())
        data = {
            "merges": [[a, b, new_id] for (a, b), new_id in ordered_merges],
            "special_tokens": [[idx, tok] for idx, tok in ordered_specials],
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        """Load learned merges and special tokens from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for a, b, new_id in data["merges"]:
            self.merges[(a, b)] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

        self.special_to_id = {}
        self.id_to_special = {}
        self.special_tokens = []
        for idx, tok in data["special_tokens"]:
            self.special_to_id[tok] = idx
            self.id_to_special[idx] = tok
            self.special_tokens.append(tok)


if __name__ == "__main__":
    corpus = (
        "cat hat mat cat sat on the mat.\n"
        "The cat likes playing with the hat and the mat!\n"
        "Building a byte-level BPE tokenizer from scratch is fun.\n"
        "BPE tokenizers split unseen words into subwords and bytes.\n"
    )

    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=300)

    print(f"Vocab size: {tokenizer.vocab_size} (learned {len(tokenizer.merges)} merges)")
    print("First 10 merges:")
    for (a, b), new_id in list(tokenizer.merges.items())[:10]:
        print(f"  {new_id}: {tokenizer.vocab[a]!r} + {tokenizer.vocab[b]!r} -> {tokenizer.vocab[new_id]!r}")

    tests = [
        "cat hat mat cat",
        "Unseenword_123! Hello? 🔥",
        "a",
        "",
    ]

    print("\nRound-trip checks:")
    for sample in tests:
        ids = tokenizer.encode(sample, add_bos=True, add_eos=True)
        decoded = tokenizer.decode(ids)
        assert decoded == sample, f"Mismatch: {decoded!r} != {sample!r}"
        print(f"  {sample!r} -> {len(ids)} IDs -> {tokenizer.token_pieces(ids)}")

    # Verify save/load round-trip in a temporary folder (no stray files left behind).
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "bpe_tokenizer.json"
        tokenizer.save(save_path)

        reloaded = BPETokenizer()
        reloaded.load(save_path)

        check_text = "The cat met a brand-new tokenizer 🔥!"
        assert reloaded.encode(check_text) == tokenizer.encode(check_text)
        assert reloaded.decode(reloaded.encode(check_text)) == check_text
        print("\nSave/load round-trip passed!")
