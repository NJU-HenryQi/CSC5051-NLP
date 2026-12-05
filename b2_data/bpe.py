"""A small, dependency-free byte-level BPE tokenizer.

This is deliberately self-contained: it trains its own merges, owns its own
vocabulary, and can encode/decode without HuggingFace ``tokenizers`` or
SentencePiece.  The implementation is designed for the TinyStories corpus
(2.2 GB of text, 4096-token vocabulary) while still being fast enough for CPU
experiments.

Vocabulary layout
-----------------
* id 0:                     ``[EOS]`` (special token)
* ids 1..256:               the 256 possible UTF-8 bytes
* ids 257..:                merge tokens, in learned order

The base symbols are bytes because that guarantees lossless encoding of any
UTF-8 text, including emoji and non-English characters.
"""

from __future__ import annotations

import heapq
import re
from collections import Counter
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

EOS_TOKEN = "[EOS]"
SPECIAL_TOKENS: Tuple[str, ...] = (EOS_TOKEN,)
EOS_ID = 0
BYTE_OFFSET = len(SPECIAL_TOKENS)  # 1
NUM_BYTES = 256
FIRST_MERGE_ID = BYTE_OFFSET + NUM_BYTES  # 257
MIN_VOCAB_SIZE = FIRST_MERGE_ID

# GPT-2-style pre-tokenization, expressed with Python's stdlib ``re`` (which
# has no \p{L}/\p{N}).  The alternatives prevent BPE merges from crossing word,
# number, punctuation, or whitespace boundaries.
PRETOKEN_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?[^\W\d_]+"
    r"| ?\d+"
    r"| ?(?:[^\s\w]|_)+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_PRETOKEN_RE = re.compile(PRETOKEN_PATTERN, re.IGNORECASE | re.UNICODE)


def iter_pretokens(text: str) -> Iterator[bytes]:
    """Yield UTF-8-encoded pre-tokens in order."""
    for match in _PRETOKEN_RE.finditer(text):
        yield match.group(0).encode("utf-8")


def count_pretokens(text: str) -> Counter:
    """Count pre-token byte strings in *text* (useful for BPE training)."""
    return Counter(iter_pretokens(text))


class ByteLevelBPE:
    """Trainable byte-level BPE tokenizer with a deterministic merge order.

    Parameters
    ----------
    vocab_size:
        Target vocabulary size, including ``[EOS]`` and the 256 byte symbols.
        If the corpus runs out of pairs first, the actual vocabulary is
        smaller; :attr:`vocab_size` reports the actual size.
    """

    def __init__(self, vocab_size: int = 4096) -> None:
        if not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer")
        if vocab_size < MIN_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be at least {MIN_VOCAB_SIZE} "
                f"(1 special token + {NUM_BYTES} bytes)"
            )
        self.target_vocab_size = vocab_size
        self.merges: List[Tuple[int, int]] = []
        self.merge_ranks: Dict[Tuple[int, int], int] = {}
        self._encode_cache: Dict[bytes, Tuple[int, ...]] = {}
        self._token_bytes: Optional[List[Optional[bytes]]] = None

    # ------------------------------------------------------------------
    # Vocabulary properties / serialization
    # ------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        """Actual vocabulary size (may be below ``target_vocab_size``)."""
        return FIRST_MERGE_ID + len(self.merges)

    @property
    def num_merges(self) -> int:
        return len(self.merges)

    def to_dict(self) -> dict:
        """JSON-serializable tokenizer description."""
        return {
            "type": "byte_level_bpe",
            "pretokenizer": PRETOKEN_PATTERN,
            "special_tokens": list(SPECIAL_TOKENS),
            "eos_token": EOS_TOKEN,
            "eos_token_id": EOS_ID,
            "byte_offset": BYTE_OFFSET,
            "first_merge_id": FIRST_MERGE_ID,
            "vocab_size": self.vocab_size,
            "merges": [[left, right] for left, right in self.merges],
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "ByteLevelBPE":
        """Rebuild an encoder from :meth:`to_dict` output."""
        merges = [(int(left), int(right)) for left, right in payload.get("merges", [])]
        payload_vocab_size = payload.get("vocab_size")
        if payload_vocab_size is None:
            target_vocab_size = FIRST_MERGE_ID + len(merges)
        else:
            target_vocab_size = int(payload_vocab_size)

        tokenizer = cls(target_vocab_size)
        tokenizer.merges = merges
        tokenizer.merge_ranks = {
            pair: rank for rank, pair in enumerate(tokenizer.merges)
        }
        if tokenizer.vocab_size != target_vocab_size:
            raise ValueError(
                "vocab_size in tokenizer payload does not match the merge list"
            )
        tokenizer._build_token_bytes()
        return tokenizer

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, pretoken_counts: Mapping[bytes, int]) -> "ByteLevelBPE":
        """Learn merges from a mapping of pre-token bytes to frequencies.

        The corpus is represented as a weighted set of *unique* pre-tokens.
        Pair counts are maintained incrementally and a lazy max-heap selects
        the most frequent pair.  Ties are broken by the smallest pair of token
        ids, making the learned vocabulary deterministic for a given corpus.
        """
        self.merges = []
        self.merge_ranks = {}
        self._encode_cache = {}
        self._token_bytes = None

        items = sorted(
            (word, int(freq))
            for word, freq in pretoken_counts.items()
            if word and int(freq) > 0
        )
        if not items:
            self._build_token_bytes()
            return self

        target_merges = self.target_vocab_size - FIRST_MERGE_ID
        if target_merges <= 0:
            self._build_token_bytes()
            return self

        # Word sequences use token ids (bytes offset by BYTE_OFFSET), not raw
        # byte values.  That keeps every merge token in the same id space.
        words: List[List[int]] = [
            [BYTE_OFFSET + byte for byte in word] for word, _ in items
        ]
        freqs: List[int] = [freq for _, freq in items]

        pair_counts: Dict[Tuple[int, int], int] = {}
        pair_words: Dict[Tuple[int, int], set] = {}

        for word_index, (sequence, freq) in enumerate(zip(words, freqs)):
            adjacent = list(zip(sequence, sequence[1:]))
            for pair in adjacent:
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
            for pair in set(adjacent):
                pair_words.setdefault(pair, set()).add(word_index)

        def make_heap() -> List[Tuple[int, int, int]]:
            heap = [(-count, pair[0], pair[1]) for pair, count in pair_counts.items()]
            heapq.heapify(heap)
            return heap

        heap = make_heap()

        def pop_best_pair() -> Optional[Tuple[int, int]]:
            while heap:
                neg_count, left, right = heapq.heappop(heap)
                pair = (left, right)
                count = pair_counts.get(pair, 0)
                if count <= 0:
                    continue
                if count != -neg_count:
                    # This entry is stale (the pair's count changed).  Put a
                    # current entry back so the pair is not lost from the heap.
                    heapq.heappush(heap, (-count, left, right))
                    continue
                if not pair_words.get(pair):
                    raise RuntimeError(f"inconsistent pair bookkeeping for {pair}")
                return pair
            return None

        for step in range(target_merges):
            pair = pop_best_pair()
            if pair is None:
                break

            new_id = FIRST_MERGE_ID + step
            self.merges.append(pair)
            self.merge_ranks[pair] = step

            affected = list(pair_words.get(pair, ()))
            before: Dict[Tuple[int, int], int] = {}
            touched = set()

            for word_index in affected:
                sequence = words[word_index]
                freq = freqs[word_index]
                old_occurrences = list(zip(sequence, sequence[1:]))
                old_pairs = set(old_occurrences)

                for old_pair in old_pairs:
                    before.setdefault(old_pair, pair_counts.get(old_pair, 0))
                # A word may contain the same pair several times (e.g.
                # "aaaa" contains three (a, a) occurrences); subtract every
                # occurrence, but remove the word from the membership set only
                # once.
                for old_pair in old_occurrences:
                    new_count = pair_counts[old_pair] - freq
                    if new_count < 0:
                        raise RuntimeError(
                            f"negative pair count for {old_pair}: {new_count}"
                        )
                    if new_count:
                        pair_counts[old_pair] = new_count
                    else:
                        del pair_counts[old_pair]
                for old_pair in old_pairs:
                    members = pair_words.get(old_pair)
                    if members is not None:
                        members.discard(word_index)
                        if not members:
                            del pair_words[old_pair]

                # Rewrite all non-overlapping occurrences, left to right.
                merged: List[int] = []
                position = 0
                length = len(sequence)
                while position < length:
                    if (
                        position + 1 < length
                        and sequence[position] == pair[0]
                        and sequence[position + 1] == pair[1]
                    ):
                        merged.append(new_id)
                        position += 2
                    else:
                        merged.append(sequence[position])
                        position += 1
                words[word_index] = merged

                new_occurrences = list(zip(merged, merged[1:]))
                new_pairs = set(new_occurrences)
                for new_pair in new_pairs:
                    before.setdefault(new_pair, pair_counts.get(new_pair, 0))
                for new_pair in new_occurrences:
                    pair_counts[new_pair] = pair_counts.get(new_pair, 0) + freq
                for new_pair in new_pairs:
                    pair_words.setdefault(new_pair, set()).add(word_index)

                touched.update(old_pairs)
                touched.update(new_pairs)

            for touched_pair in touched:
                count = pair_counts.get(touched_pair, 0)
                if count > before.get(touched_pair, 0):
                    heapq.heappush(
                        heap,
                        (-count, touched_pair[0], touched_pair[1]),
                    )

            # Lazy heap entries from old vocabulary tokens can accumulate.
            # Rebuild occasionally; this caps memory and also restores a valid
            # entry for every live pair.
            if len(heap) > max(100_000, 4 * len(pair_counts)):
                heap = make_heap()

        self._build_token_bytes()
        return self

    def _build_token_bytes(self) -> None:
        token_bytes: List[Optional[bytes]] = [None] * self.vocab_size
        token_bytes[EOS_ID] = EOS_TOKEN.encode("utf-8")
        for byte in range(NUM_BYTES):
            token_bytes[BYTE_OFFSET + byte] = bytes([byte])
        for rank, (left, right) in enumerate(self.merges):
            left_bytes = token_bytes[left]
            right_bytes = token_bytes[right]
            if left_bytes is None or right_bytes is None:
                raise ValueError(f"merge {rank} refers to an unknown token")
            token_bytes[FIRST_MERGE_ID + rank] = left_bytes + right_bytes
        self._token_bytes = token_bytes

    # ------------------------------------------------------------------
    # Encoding / decoding
    # ------------------------------------------------------------------
    def encode_pretoken(self, pretoken: bytes) -> Tuple[int, ...]:
        """Encode one pre-tokenized byte string, using a cache."""
        cached = self._encode_cache.get(pretoken)
        if cached is not None:
            return cached
        result = tuple(self._encode_bytes_uncached(pretoken))
        self._encode_cache[pretoken] = result
        return result

    def _encode_bytes_uncached(self, data: bytes) -> List[int]:
        symbols = [BYTE_OFFSET + byte for byte in data]
        if len(symbols) < 2:
            return symbols

        ranks = self.merge_ranks
        n = len(symbols)
        previous = [index - 1 for index in range(n)]
        following = [index + 1 for index in range(n)]
        following[-1] = -1
        alive = [True] * n

        heap: List[Tuple[int, int]] = []
        for index in range(n - 1):
            rank = ranks.get((symbols[index], symbols[index + 1]))
            if rank is not None:
                heapq.heappush(heap, (rank, index))

        while heap:
            rank, index = heapq.heappop(heap)
            if not alive[index]:
                continue
            right_index = following[index]
            if right_index == -1 or not alive[right_index]:
                continue
            if (symbols[index], symbols[right_index]) != self.merges[rank]:
                continue

            # Merge the right symbol into the left slot.
            symbols[index] = FIRST_MERGE_ID + rank
            alive[right_index] = False
            following[index] = following[right_index]
            if following[index] != -1:
                previous[following[index]] = index

            left_index = previous[index]
            if left_index != -1:
                new_rank = ranks.get((symbols[left_index], symbols[index]))
                if new_rank is not None:
                    heapq.heappush(heap, (new_rank, left_index))
            if following[index] != -1:
                new_rank = ranks.get((symbols[index], symbols[following[index]]))
                if new_rank is not None:
                    heapq.heappush(heap, (new_rank, index))

        return [symbols[index] for index in range(n) if alive[index]]

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        """Encode text to token ids."""
        ids: List[int] = []
        for pretoken in iter_pretokens(text):
            ids.extend(self.encode_pretoken(pretoken))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Iterable[int], include_special: bool = False) -> str:
        """Decode token ids back to text.

        ``[EOS]`` is skipped unless ``include_special=True``.
        """
        if self._token_bytes is None:
            self._build_token_bytes()
        pieces: List[bytes] = []
        for raw_id in ids:
            token_id = int(raw_id)
            if token_id == EOS_ID:
                if include_special:
                    pieces.append(EOS_TOKEN.encode("utf-8"))
                continue
            if token_id < 0 or token_id >= len(self._token_bytes):
                raise ValueError(f"token id out of range: {token_id}")
            piece = self._token_bytes[token_id]
            if piece is None:
                raise ValueError(f"token id has no byte representation: {token_id}")
            pieces.append(piece)
        return b"".join(pieces).decode("utf-8", errors="replace")

    def clear_cache(self) -> None:
        self._encode_cache.clear()
