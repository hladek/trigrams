"""A small, in-memory trigram language model.

The model uses interpolated modified Kneser--Ney smoothing.  Its public
scoring interface works with integer token IDs; :class:`VocabularyTokenizer`
provides the corresponding string-to-ID mapping.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from tokenizers import Encoding, Tokenizer


Tokenization = Literal["whitespace", "character", "huggingface"]


class VocabularyTokenizer:
    """Configurable text tokenizer backed by a fixed string vocabulary.

    ``whitespace`` tokenization splits on runs of whitespace. ``character``
    tokenization emits every character, including whitespace characters.
    """

    UNK = "<unk>"
    BOS = "<s>"
    EOS = "</s>"
    SPECIAL_TOKENS = (UNK, BOS, EOS)

    def __init__(
        self,
        vocabulary: Iterable[str],
        *,
        tokenization: Tokenization = "whitespace",
    ) -> None:
        if tokenization not in ("whitespace", "character"):
            raise ValueError(
                "tokenization must be either 'whitespace' or 'character'"
            )

        tokens = list(vocabulary)
        if any(not isinstance(token, str) for token in tokens):
            raise TypeError("all vocabulary entries must be strings")
        if len(tokens) != len(set(tokens)):
            raise ValueError("vocabulary entries must be unique")

        for special_token in self.SPECIAL_TOKENS:
            if special_token not in tokens:
                tokens.append(special_token)

        self._id_to_token = tuple(tokens)
        self._token_to_id = MappingProxyType(
            {token: token_id for token_id, token in enumerate(tokens)}
        )
        self._tokenization: Tokenization = tokenization

    @property
    def tokenization(self) -> Tokenization:
        """The strategy used by :meth:`tokenize`."""
        return self._tokenization

    @property
    def vocabulary(self) -> tuple[str, ...]:
        return self._id_to_token

    @property
    def token_to_id(self) -> Mapping[str, int]:
        return self._token_to_id

    @property
    def unk_id(self) -> int:
        return self._token_to_id[self.UNK]

    @property
    def bos_id(self) -> int:
        return self._token_to_id[self.BOS]

    @property
    def eos_id(self) -> int:
        return self._token_to_id[self.EOS]

    def __len__(self) -> int:
        return len(self._id_to_token)

    @property
    def token_ids(self) -> tuple[int, ...]:
        return tuple(range(len(self)))

    def tokenize(self, text: str) -> list[str]:
        """Split text using the configured tokenization strategy."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if self.tokenization == "whitespace":
            return text.split()
        return list(text)

    def encode(self, tokens: Iterable[str]) -> list[int]:
        """Map tokens to IDs, mapping out-of-vocabulary tokens to ``<unk>``."""
        encoded: list[int] = []
        for token in tokens:
            if not isinstance(token, str):
                raise TypeError("tokens must be strings")
            if token in (self.BOS, self.EOS):
                raise ValueError(
                    "sentence boundary tokens are inserted automatically"
                )
            encoded.append(self._token_to_id.get(token, self.unk_id))
        return encoded

    def encode_text(self, text: str) -> list[int]:
        return self.encode(self.tokenize(text))

    def decode(self, token_ids: Iterable[int]) -> list[str]:
        decoded: list[str] = []
        for token_id in token_ids:
            self._validate_id(token_id)
            decoded.append(self._id_to_token[token_id])
        return decoded

    def _validate_id(self, token_id: int) -> None:
        if type(token_id) is not int or not 0 <= token_id < len(self):
            raise ValueError(f"invalid token ID: {token_id!r}")


class HuggingFaceTokenizer:
    """Adapt an existing :mod:`tokenizers` tokenizer for the language model.

    Text is encoded without the Hugging Face tokenizer's post-processed special
    tokens because sentence boundaries are managed by :class:`TrigramLanguageModel`.
    Existing vocabulary IDs are preserved. Missing ``<unk>``, ``<s>``, and
    ``</s>`` entries are added only to this adapter; the wrapped tokenizer is
    never modified.
    """

    UNK = VocabularyTokenizer.UNK
    BOS = VocabularyTokenizer.BOS
    EOS = VocabularyTokenizer.EOS

    def __init__(self, tokenizer: Tokenizer) -> None:
        if not isinstance(tokenizer, Tokenizer):
            raise TypeError("tokenizer must be a tokenizers.Tokenizer")

        vocabulary = tokenizer.get_vocab(with_added_tokens=True)
        if set(vocabulary.values()) != set(range(len(vocabulary))):
            raise ValueError(
                "the Hugging Face tokenizer vocabulary IDs must be contiguous"
            )

        id_to_token = [""] * len(vocabulary)
        for token, token_id in vocabulary.items():
            id_to_token[token_id] = token

        self._tokenizer = tokenizer
        token_to_id = dict(vocabulary)

        configured_unk = getattr(tokenizer.model, "unk_token", None)
        unk_token = configured_unk if configured_unk in token_to_id else self.UNK
        self._unk_id = self._get_or_append(token_to_id, id_to_token, unk_token)
        self._bos_id = self._get_or_append(token_to_id, id_to_token, self.BOS)
        self._eos_id = self._get_or_append(token_to_id, id_to_token, self.EOS)

        self._id_to_token = tuple(id_to_token)
        self._token_to_id = MappingProxyType(token_to_id)

    @staticmethod
    def _get_or_append(
        token_to_id: dict[str, int], id_to_token: list[str], token: str
    ) -> int:
        token_id = token_to_id.get(token)
        if token_id is not None:
            return token_id
        token_id = len(id_to_token)
        token_to_id[token] = token_id
        id_to_token.append(token)
        return token_id

    @property
    def backend(self) -> Tokenizer:
        """The wrapped tokenizer instance."""
        return self._tokenizer

    @property
    def tokenization(self) -> Tokenization:
        return "huggingface"

    @property
    def vocabulary(self) -> tuple[str, ...]:
        return self._id_to_token

    @property
    def token_to_id(self) -> Mapping[str, int]:
        return self._token_to_id

    @property
    def token_ids(self) -> tuple[int, ...]:
        return tuple(range(len(self)))

    @property
    def unk_id(self) -> int:
        return self._unk_id

    @property
    def bos_id(self) -> int:
        return self._bos_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    def __len__(self) -> int:
        return len(self._id_to_token)

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text with the wrapped tokenizer, without special tokens."""
        return self._encode(text).tokens

    def encode(self, tokens: Iterable[str]) -> list[int]:
        """Map already-tokenized Hugging Face token strings to their IDs."""
        encoded: list[int] = []
        for token in tokens:
            if not isinstance(token, str):
                raise TypeError("tokens must be strings")
            token_id = self._token_to_id.get(token, self.unk_id)
            if token_id in (self.bos_id, self.eos_id):
                raise ValueError("sentence boundary tokens are inserted automatically")
            encoded.append(token_id)
        return encoded

    def encode_text(self, text: str) -> list[int]:
        """Encode raw text without adding tokenizer-specific special tokens."""
        return list(self._encode(text).ids)

    def decode(self, token_ids: Iterable[int]) -> list[str]:
        decoded: list[str] = []
        for token_id in token_ids:
            self._validate_id(token_id)
            decoded.append(self._id_to_token[token_id])
        return decoded

    def _encode(self, text: str) -> Encoding:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self._tokenizer.encode(text, add_special_tokens=False)

    def _validate_id(self, token_id: int) -> None:
        if type(token_id) is not int or not 0 <= token_id < len(self):
            raise ValueError(f"invalid token ID: {token_id!r}")


@dataclass(frozen=True)
class _Discounts:
    one: float
    two: float
    three_plus: float

    def for_count(self, count: int) -> float:
        if count == 1:
            return self.one
        if count == 2:
            return self.two
        return self.three_plus


class TrigramLanguageModel:
    """Fixed-vocabulary trigram model with modified Kneser--Ney smoothing."""

    def __init__(
        self,
        vocabulary: Iterable[str] | Tokenizer | None = None,
        *,
        tokenization: Tokenization = "whitespace",
        tokenizer: Tokenizer | HuggingFaceTokenizer | None = None,
        unk_pseudocount: float = 1.0,
        fallback_discount: float = 0.75,
    ) -> None:
        if not math.isfinite(unk_pseudocount) or unk_pseudocount <= 0:
            raise ValueError("unk_pseudocount must be finite and greater than zero")
        if not math.isfinite(fallback_discount) or not 0 < fallback_discount < 1:
            raise ValueError("fallback_discount must be finite and between 0 and 1")

        if isinstance(vocabulary, Tokenizer):
            if tokenizer is not None:
                raise ValueError("pass a Hugging Face tokenizer only once")
            tokenizer = vocabulary
            vocabulary = None

        if tokenizer is not None:
            if vocabulary is not None:
                raise ValueError("vocabulary and tokenizer are mutually exclusive")
            if tokenization != "whitespace":
                raise ValueError(
                    "tokenization cannot be set when using a Hugging Face tokenizer"
                )
            self.tokenizer = (
                tokenizer
                if isinstance(tokenizer, HuggingFaceTokenizer)
                else HuggingFaceTokenizer(tokenizer)
            )
        else:
            if vocabulary is None:
                raise ValueError("vocabulary or tokenizer must be provided")
            if tokenization == "huggingface":
                raise ValueError(
                    "tokenization='huggingface' requires a Hugging Face tokenizer"
                )
            self.tokenizer = VocabularyTokenizer(vocabulary, tokenization=tokenization)
        self.unk_pseudocount = float(unk_pseudocount)
        self.fallback_discount = float(fallback_discount)
        self._prediction_ids = tuple(
            token_id
            for token_id in self.tokenizer.token_ids
            if token_id != self.tokenizer.bos_id
        )
        self._clear()

    @property
    def prediction_ids(self) -> tuple[int, ...]:
        """IDs that may be predicted (all vocabulary items except ``<s>``)."""
        return self._prediction_ids

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    def _clear(self) -> None:
        self.unigram_counts: Counter[int] = Counter()
        self.bigram_counts: Counter[tuple[int, int]] = Counter()
        self.trigram_counts: Counter[tuple[int, int, int]] = Counter()
        self._continuation_bigram_counts: Counter[tuple[int, int]] = Counter()
        self._trigram_context_totals: Counter[tuple[int, int]] = Counter()
        self._bigram_context_totals: Counter[int] = Counter()
        self._trigram_backoff_weights: dict[tuple[int, int], float] = {}
        self._bigram_backoff_weights: dict[int, float] = {}
        fallback = _Discounts(
            self.fallback_discount,
            self.fallback_discount,
            self.fallback_discount,
        )
        self._trigram_discounts = fallback
        self._bigram_discounts = fallback
        self._continuation_unigram_counts: Counter[int] = Counter()
        self._continuation_total = 0.0
        self._is_trained = False

    def fit(self, sentences: Iterable[Sequence[str]]) -> TrigramLanguageModel:
        """Reset and train the model from an iterable of tokenized sentences."""

        def encoded_sentences():
            for sentence in sentences:
                if isinstance(sentence, (str, bytes)):
                    raise TypeError("each sentence must be a sequence of string tokens")
                yield self.tokenizer.encode(sentence)

        return self.fit_ids(encoded_sentences())

    def fit_texts(self, sentences: Iterable[str]) -> TrigramLanguageModel:
        """Reset and train the model by tokenizing each raw-text sentence."""

        def encoded_sentences():
            for sentence in sentences:
                if not isinstance(sentence, str):
                    raise TypeError("each sentence must be a string")
                yield self.tokenizer.encode_text(sentence)

        return self.fit_ids(encoded_sentences())

    def fit_ids(self, sentences: Iterable[Sequence[int]]) -> TrigramLanguageModel:
        """Reset and train the model from token-ID sentences."""
        unigram_counts: Counter[int] = Counter()
        bigram_counts: Counter[tuple[int, int]] = Counter()
        trigram_counts: Counter[tuple[int, int, int]] = Counter()
        bos_id = self.tokenizer.bos_id
        eos_id = self.tokenizer.eos_id

        for sentence in sentences:
            if isinstance(sentence, (str, bytes)):
                raise TypeError("each sentence must be a sequence of token IDs")
            token_ids = list(sentence)
            for token_id in token_ids:
                self.tokenizer._validate_id(token_id)
                if token_id in (bos_id, eos_id):
                    raise ValueError(
                        "sentence boundary tokens are inserted automatically"
                    )
            bounded = [bos_id, bos_id, *token_ids, eos_id]
            for index in range(2, len(bounded)):
                previous_two, previous, current = bounded[index - 2 : index + 1]
                unigram_counts[current] += 1
                bigram_counts[previous, current] += 1
                trigram_counts[previous_two, previous, current] += 1

        continuation_predecessors: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for previous_two, previous, current in trigram_counts:
            continuation_predecessors[previous, current].add(previous_two)
        continuation_bigrams = Counter(
            {
                bigram: len(predecessors)
                for bigram, predecessors in continuation_predecessors.items()
            }
        )

        continuation_unigrams: Counter[int] = Counter()
        for previous, current in continuation_bigrams:
            continuation_unigrams[current] += 1

        trigram_context_totals: Counter[tuple[int, int]] = Counter()
        trigram_context_discounts: Counter[tuple[int, int]] = Counter()
        trigram_discounts = self._estimate_discounts(trigram_counts.values())
        for (previous_two, previous, _), count in trigram_counts.items():
            context = (previous_two, previous)
            trigram_context_totals[context] += count
            trigram_context_discounts[context] += trigram_discounts.for_count(count)

        bigram_context_totals: Counter[int] = Counter()
        bigram_context_discounts: Counter[int] = Counter()
        bigram_discounts = self._estimate_discounts(continuation_bigrams.values())
        for (previous, _), count in continuation_bigrams.items():
            bigram_context_totals[previous] += count
            bigram_context_discounts[previous] += bigram_discounts.for_count(count)

        self.unigram_counts = unigram_counts
        self.bigram_counts = bigram_counts
        self.trigram_counts = trigram_counts
        self._continuation_bigram_counts = continuation_bigrams
        self._continuation_unigram_counts = continuation_unigrams
        self._trigram_context_totals = trigram_context_totals
        self._bigram_context_totals = bigram_context_totals
        self._trigram_discounts = trigram_discounts
        self._bigram_discounts = bigram_discounts
        self._trigram_backoff_weights = {
            context: trigram_context_discounts[context] / total
            for context, total in trigram_context_totals.items()
        }
        self._bigram_backoff_weights = {
            context: bigram_context_discounts[context] / total
            for context, total in bigram_context_totals.items()
        }
        self._continuation_total = (
            float(sum(continuation_unigrams.values())) + self.unk_pseudocount
        )
        self._is_trained = True
        return self

    def conditional_probability(
        self, token_id: int, history_ids: Sequence[int] = ()
    ) -> float:
        """Return ``P(token_id | history_ids)`` using up to two history IDs."""
        self._require_trained()
        self.tokenizer._validate_id(token_id)
        if token_id == self.tokenizer.bos_id:
            raise ValueError("<s> cannot be predicted")
        for history_id in history_ids:
            self.tokenizer._validate_id(history_id)

        unigram_probability = self._unigram_probability(token_id)
        if not history_ids:
            return unigram_probability

        previous = history_ids[-1]
        bigram_probability = self._bigram_probability(
            previous, token_id, unigram_probability
        )
        if len(history_ids) < 2:
            return bigram_probability

        context = (history_ids[-2], previous)
        context_total = self._trigram_context_totals.get(context, 0)
        if context_total == 0:
            return bigram_probability

        count = self.trigram_counts.get((*context, token_id), 0)
        discounted_probability = 0.0
        if count:
            discount = self._trigram_discounts.for_count(count)
            discounted_probability = max(count - discount, 0.0) / context_total
        return (
            discounted_probability
            + self._trigram_backoff_weights[context] * bigram_probability
        )

    def score_ids(self, token_ids: Sequence[int]) -> float:
        """Return the base-10 log probability of one automatically bounded sentence."""
        self._require_trained()
        validated_ids = list(token_ids)
        for token_id in validated_ids:
            self.tokenizer._validate_id(token_id)
            if token_id in (self.tokenizer.bos_id, self.tokenizer.eos_id):
                raise ValueError(
                    "sentence boundary tokens are inserted automatically"
                )

        history = [self.tokenizer.bos_id, self.tokenizer.bos_id]
        log_probability = 0.0
        for token_id in (*validated_ids, self.tokenizer.eos_id):
            probability = self.conditional_probability(token_id, history)
            if probability == 0.0:
                return -math.inf
            log_probability += math.log10(probability)
            history.append(token_id)
        return log_probability

    def score_text(self, text: str) -> float:
        """Tokenize and return the base-10 log probability of raw text."""
        return self.score_ids(self.tokenizer.encode_text(text))

    def _unigram_probability(self, token_id: int) -> float:
        count = float(self._continuation_unigram_counts.get(token_id, 0))
        if token_id == self.tokenizer.unk_id:
            count += self.unk_pseudocount
        return count / self._continuation_total

    def _bigram_probability(
        self, previous: int, current: int, unigram_probability: float
    ) -> float:
        context_total = self._bigram_context_totals.get(previous, 0)
        if context_total == 0:
            return unigram_probability

        count = self._continuation_bigram_counts.get((previous, current), 0)
        discounted_probability = 0.0
        if count:
            discount = self._bigram_discounts.for_count(count)
            discounted_probability = max(count - discount, 0.0) / context_total
        return (
            discounted_probability
            + self._bigram_backoff_weights[previous] * unigram_probability
        )

    def _estimate_discounts(self, counts: Iterable[int]) -> _Discounts:
        counts_of_counts = Counter(counts)
        n1 = counts_of_counts[1]
        n2 = counts_of_counts[2]
        n3 = counts_of_counts[3]
        n4 = counts_of_counts[4]
        fallback = self.fallback_discount

        if n1 == 0 or n2 == 0:
            return _Discounts(fallback, fallback, fallback)

        y = n1 / (n1 + 2 * n2)

        def estimate(value: float | None, upper_bound: float) -> float:
            if value is None or not math.isfinite(value) or value <= 0:
                return fallback
            return min(value, upper_bound)

        d1 = estimate(1 - 2 * y * n2 / n1, 1.0)
        d2 = estimate(2 - 3 * y * n3 / n2 if n3 else None, 2.0)
        d3 = estimate(3 - 4 * y * n4 / n3 if n3 and n4 else None, 3.0)
        return _Discounts(d1, d2, d3)

    def _require_trained(self) -> None:
        if not self._is_trained:
            raise RuntimeError("the language model must be fitted before scoring")


__all__ = [
    "HuggingFaceTokenizer",
    "Tokenization",
    "TrigramLanguageModel",
    "VocabularyTokenizer",
]
