"""A small, in-memory trigram language model.

The model uses interpolated modified Kneser--Ney smoothing.  Its public
scoring interface works with integer token IDs; :class:`HuggingFaceTokenizer`
provides the corresponding string-to-ID mapping.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from tokenizers import Encoding, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split, WhitespaceSplit
from tokenizers.processors import TemplateProcessing


Tokenization = Literal["whitespace", "character", "huggingface"]


class HuggingFaceTokenizer:
    """Hugging Face-backed tokenizer for the language model.

    A string vocabulary creates a ``WordLevel`` tokenizer using whitespace or
    character pre-tokenization. An existing :class:`tokenizers.Tokenizer` is
    wrapped without modifying it. Text is always encoded without post-processed
    special tokens because sentence boundaries are managed by the language model.
    """

    DEFAULT_UNK = "[UNK]"
    DEFAULT_BOS = "[BOS]"
    DEFAULT_EOS = "[EOS]"

    def __init__(
        self,
        vocabulary_or_tokenizer: Iterable[str] | Tokenizer,
        *,
        tokenization: Tokenization = "whitespace",
        unk_token: str | None = None,
        bos_token: str | None = None,
        eos_token: str | None = None,
    ) -> None:
        if isinstance(vocabulary_or_tokenizer, Tokenizer):
            if tokenization != "whitespace":
                raise ValueError(
                    "tokenization cannot be set when wrapping an existing tokenizer"
                )
            tokenizer = vocabulary_or_tokenizer
            tokenization = "huggingface"
            vocabulary = tokenizer.get_vocab(with_added_tokens=True)
            unk_token, bos_token, eos_token = self._resolve_existing_special_tokens(
                tokenizer, vocabulary, unk_token, bos_token, eos_token
            )
        else:
            if tokenization not in ("whitespace", "character"):
                raise ValueError(
                    "tokenization must be either 'whitespace' or 'character'"
                )
            unk_token = unk_token or self.DEFAULT_UNK
            bos_token = bos_token or self.DEFAULT_BOS
            eos_token = eos_token or self.DEFAULT_EOS
            self._validate_special_tokens(unk_token, bos_token, eos_token)
            tokenizer = self._build_tokenizer(
                vocabulary_or_tokenizer,
                tokenization,
                unk_token,
                bos_token,
                eos_token,
            )
            vocabulary = tokenizer.get_vocab(with_added_tokens=True)

        if set(vocabulary.values()) != set(range(len(vocabulary))):
            raise ValueError(
                "the Hugging Face tokenizer vocabulary IDs must be contiguous"
            )

        id_to_token = [""] * len(vocabulary)
        for token, token_id in vocabulary.items():
            id_to_token[token_id] = token

        self._tokenizer = tokenizer
        self._tokenization = tokenization
        self._unk_token = unk_token
        self._bos_token = bos_token
        self._eos_token = eos_token
        self._id_to_token = tuple(id_to_token)
        self._token_to_id = MappingProxyType(dict(vocabulary))
        self._unk_id = vocabulary[unk_token]
        self._bos_id = vocabulary[bos_token]
        self._eos_id = vocabulary[eos_token]

    @staticmethod
    def _validate_special_tokens(unk_token: str, bos_token: str, eos_token: str) -> None:
        special_tokens = (unk_token, bos_token, eos_token)
        if any(not isinstance(token, str) or not token for token in special_tokens):
            raise ValueError("special tokens must be non-empty strings")
        if len(set(special_tokens)) != len(special_tokens):
            raise ValueError("unk, bos, and eos tokens must be distinct")

    @classmethod
    def _build_tokenizer(
        cls,
        vocabulary: Iterable[str],
        tokenization: Tokenization,
        unk_token: str,
        bos_token: str,
        eos_token: str,
    ) -> Tokenizer:
        tokens = list(vocabulary)
        if any(not isinstance(token, str) for token in tokens):
            raise TypeError("all vocabulary entries must be strings")
        if len(tokens) != len(set(tokens)):
            raise ValueError("vocabulary entries must be unique")

        # KenLM practice: <unk> is the very first entry (index 0) in the vocabulary.
        # BOS/EOS go after the real vocabulary.
        if unk_token not in tokens:
            tokens.insert(0, unk_token)
        for special_token in (bos_token, eos_token):
            if special_token not in tokens:
                tokens.append(special_token)

        token_to_id = {token: token_id for token_id, token in enumerate(tokens)}
        tokenizer = Tokenizer(WordLevel(token_to_id, unk_token=unk_token))
        tokenizer.add_special_tokens([unk_token, bos_token, eos_token])
        tokenizer.pre_tokenizer = (
            WhitespaceSplit()
            if tokenization == "whitespace"
            else Split(pattern="", behavior="isolated")
        )
        tokenizer.post_processor = TemplateProcessing(
            single=f"{bos_token} $A {eos_token}",
            special_tokens=[
                (bos_token, token_to_id[bos_token]),
                (eos_token, token_to_id[eos_token]),
            ],
        )
        return tokenizer

    @classmethod
    def _resolve_existing_special_tokens(
        cls,
        tokenizer: Tokenizer,
        vocabulary: Mapping[str, int],
        unk_token: str | None,
        bos_token: str | None,
        eos_token: str | None,
    ) -> tuple[str, str, str]:
        configured_unk = getattr(tokenizer.model, "unk_token", None)
        unk_token = unk_token or configured_unk

        if bos_token is None or eos_token is None:
            for candidate_bos, candidate_eos in (
                (cls.DEFAULT_BOS, cls.DEFAULT_EOS),
                ("[CLS]", "[SEP]"),
                ("<s>", "</s>"),
            ):
                if candidate_bos in vocabulary and candidate_eos in vocabulary:
                    bos_token = bos_token or candidate_bos
                    eos_token = eos_token or candidate_eos
                    break

        if unk_token is None or bos_token is None or eos_token is None:
            raise ValueError(
                "unk_token, bos_token, and eos_token must identify the existing "
                "tokenizer's special tokens"
            )
        cls._validate_special_tokens(unk_token, bos_token, eos_token)
        missing = [
            token
            for token in (unk_token, bos_token, eos_token)
            if token not in vocabulary
        ]
        if missing:
            raise ValueError(
                "special tokens are not in the existing tokenizer vocabulary: "
                + ", ".join(repr(token) for token in missing)
            )
        return unk_token, bos_token, eos_token

    @classmethod
    def _from_serialized(
        cls,
        serialized: str,
        *,
        tokenization: Tokenization,
        unk_token: str,
        bos_token: str,
        eos_token: str,
    ) -> HuggingFaceTokenizer:
        if tokenization not in ("whitespace", "character", "huggingface"):
            raise ValueError(f"invalid saved tokenization: {tokenization!r}")
        try:
            backend = Tokenizer.from_str(serialized)
        except Exception as error:
            raise ValueError(f"invalid saved tokenizer: {error}") from error
        tokenizer = cls(
            backend,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
        )
        tokenizer._tokenization = tokenization
        return tokenizer

    @property
    def backend(self) -> Tokenizer:
        """The wrapped tokenizer instance."""
        return self._tokenizer

    @property
    def tokenization(self) -> Tokenization:
        return self._tokenization

    @property
    def unk_token(self) -> str:
        return self._unk_token

    @property
    def bos_token(self) -> str:
        return self._bos_token

    @property
    def eos_token(self) -> str:
        return self._eos_token

    @property
    def vocabulary(self) -> tuple[str, ...]:
        return self._id_to_token

    @property
    def token_to_id(self) -> Mapping[str, int]:
        return self._token_to_id

    @property
    def _vocabulary_set(self) -> set[str]:
        """Set of tokens in the vocabulary (for fast OOV detection)."""
        return set(self._token_to_id.keys()) - {
            self._bos_token,
            self._eos_token,
        }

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
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if self.tokenization in ("whitespace", "character"):
            assert self._tokenizer.pre_tokenizer is not None
            return [
                token
                for token, _ in self._tokenizer.pre_tokenizer.pre_tokenize_str(text)
            ]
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
    """Fixed-vocabulary trigram model with interpolated Kneser--Ney smoothing.

    Follows KenLM practices: the unknown token sits at index 0 in the vocabulary.
    When <unk> was never seen in training, it receives a backing probability
    derived from the singleton leftover mass so that out-of-vocabulary words
    still receive finite probability.
    """

    _FILE_FORMAT = "tokeneval.trigram-language-model"
    _FILE_VERSION = 1

    def __init__(
        self,
        vocabulary: Iterable[str] | Tokenizer | None = None,
        *,
        tokenization: Tokenization = "whitespace",
        tokenizer: Tokenizer | HuggingFaceTokenizer | None = None,
        unk_token: str | None = None,
        bos_token: str | None = None,
        eos_token: str | None = None,
        fallback_discount: float = 0.75,
    ) -> None:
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
            if isinstance(tokenizer, HuggingFaceTokenizer):
                if any(token is not None for token in (unk_token, bos_token, eos_token)):
                    raise ValueError(
                        "special tokens are already configured on HuggingFaceTokenizer"
                    )
                if tokenization != "whitespace":
                    raise ValueError(
                        "tokenization cannot be set when using a configured tokenizer"
                    )
                self.tokenizer = tokenizer
            else:
                self.tokenizer = HuggingFaceTokenizer(
                    tokenizer,
                    tokenization=tokenization,
                    unk_token=unk_token,
                    bos_token=bos_token,
                    eos_token=eos_token,
                )
        else:
            if vocabulary is None:
                raise ValueError("vocabulary or tokenizer must be provided")
            if tokenization == "huggingface":
                raise ValueError(
                    "tokenization='huggingface' requires a Hugging Face tokenizer"
                )
            self.tokenizer = HuggingFaceTokenizer(
                vocabulary,
                tokenization=tokenization,
                unk_token=unk_token,
                bos_token=bos_token,
                eos_token=eos_token,
            )
        self.fallback_discount = float(fallback_discount)
        self._prediction_ids = tuple(
            token_id
            for token_id in self.tokenizer.token_ids
            if token_id != self.tokenizer.bos_id
        )
        self._clear()

    @property
    def prediction_ids(self) -> tuple[int, ...]:
        """IDs that may be predicted (all vocabulary items except BOS)."""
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
        self._unk_backing_probability: float = 0.0
        self._is_trained = False
        self._training_oov_tokens: Counter[str] = Counter()
        self._testing_oov_tokens: Counter[str] = Counter()

    def fit(self, sentences: Iterable[Sequence[str]]) -> TrigramLanguageModel:
        """Reset and train the model from an iterable of tokenized sentences."""
        self._clear()

        def encoded_sentences():
            vocab = self.tokenizer._vocabulary_set
            oov = self._training_oov_tokens
            for sentence in sentences:
                if isinstance(sentence, (str, bytes)):
                    raise TypeError("each sentence must be a sequence of string tokens")
                for token in sentence:
                    if token not in vocab:
                        oov[token] += 1
                yield self.tokenizer.encode(sentence)

        return self.fit_ids(encoded_sentences())

    def fit_texts(
        self, sentences: Iterable[str], drop_oov: bool = False
    ) -> TrigramLanguageModel:
        """Reset and train the model by tokenizing each raw-text sentence.

        When *drop_oov* is true, tokens not in the vocabulary are removed
        from each sentence before training rather than being replaced with
        the unknown token.
        """
        vocab = self.tokenizer._vocabulary_set

        def encoded_sentences():
            for sentence in sentences:
                if not isinstance(sentence, str):
                    raise TypeError("each sentence must be a string")
                if drop_oov:
                    tokens = self.tokenizer.tokenize(sentence)
                    tokens = [t for t in tokens if t in vocab]
                    yield self.tokenizer.encode(tokens)
                else:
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

        self._set_fitted_counts(unigram_counts, bigram_counts, trigram_counts)
        return self

    def _set_fitted_counts(
        self,
        unigram_counts: Counter[int],
        bigram_counts: Counter[tuple[int, int]],
        trigram_counts: Counter[tuple[int, int, int]],
    ) -> None:
        continuation_predecessors: defaultdict[
            tuple[int, int], set[int]
        ] = defaultdict(set)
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

        # KenLM practice: if <unk> was never seen in training, assign it a
        # backing probability derived from the singleton leftover mass so that
        # out-of-vocabulary words still receive finite probability.
        continuation_total = float(sum(continuation_unigrams.values()))
        self._continuation_total = continuation_total
        unk_id = self.tokenizer.unk_id
        unk_count = unigram_counts.get(unk_id, 0)
        if unk_count == 0 and continuation_total > 0:
            # alpha = KN unigram probability of unseen events = d1 * n1 / N
            # This is the mass reserved for unseen events in the KN distribution.
            # The backing probability for unk is alpha * (1 - bigram_backoff_weight),
            # which accounts for how much of that mass actually flows through backoff.
            d1_bigram = bigram_discounts.one
            counts_of_counts = Counter(continuation_bigrams.values())
            n1_bigram = counts_of_counts[1]
            alpha = d1_bigram * n1_bigram / continuation_total
            # Clamp alpha to [0, 1) to avoid negative backing probability
            alpha = min(alpha, 0.999)
            self._unk_backing_probability = alpha
        else:
            self._unk_backing_probability = 0.0

        self._trigram_backoff_weights = {
            context: trigram_context_discounts[context] / total
            for context, total in trigram_context_totals.items()
        }
        self._bigram_backoff_weights = {
            context: bigram_context_discounts[context] / total
            for context, total in bigram_context_totals.items()
        }
        self._is_trained = True

    def save(self, path: str | Path) -> None:
        """Save the tokenizer, configuration, and learned counts as JSON."""
        payload = {
            "format": self._FILE_FORMAT,
            "version": self._FILE_VERSION,
            "tokenizer": {
                "json": self.tokenizer.backend.to_str(),
                "tokenization": self.tokenizer.tokenization,
                "unk_token": self.tokenizer.unk_token,
                "bos_token": self.tokenizer.bos_token,
                "eos_token": self.tokenizer.eos_token,
            },
            "configuration": {
                "fallback_discount": self.fallback_discount,
            },
            "trained": self.is_trained,
            "trigram_counts": [
                [previous_two, previous, current, count]
                for (previous_two, previous, current), count in sorted(
                    self.trigram_counts.items()
                )
            ],
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> TrigramLanguageModel:
        """Load a model previously written by :meth:`save`."""
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid model JSON: {error}") from error

        if not isinstance(payload, dict) or payload.get("format") != cls._FILE_FORMAT:
            raise ValueError("file is not a tokeneval trigram language model")
        if payload.get("version") != cls._FILE_VERSION:
            raise ValueError(f"unsupported model version: {payload.get('version')!r}")

        try:
            tokenizer_data = payload["tokenizer"]
            configuration = payload["configuration"]
            tokenizer = HuggingFaceTokenizer._from_serialized(
                tokenizer_data["json"],
                tokenization=tokenizer_data["tokenization"],
                unk_token=tokenizer_data["unk_token"],
                bos_token=tokenizer_data["bos_token"],
                eos_token=tokenizer_data["eos_token"],
            )
            model = cls(
                tokenizer=tokenizer,
                fallback_discount=configuration["fallback_discount"],
            )
            trained = payload["trained"]
            serialized_counts = payload["trigram_counts"]
        except (KeyError, TypeError) as error:
            raise ValueError("model file is missing required data") from error

        if type(trained) is not bool or not isinstance(serialized_counts, list):
            raise ValueError("model file contains invalid training data")

        trigram_counts: Counter[tuple[int, int, int]] = Counter()
        for entry in serialized_counts:
            if not isinstance(entry, list) or len(entry) != 4:
                raise ValueError("model file contains an invalid trigram count")
            previous_two, previous, current, count = entry
            for token_id in (previous_two, previous, current):
                model.tokenizer._validate_id(token_id)
            if current == model.tokenizer.bos_id:
                raise ValueError("model file predicts the BOS token")
            if type(count) is not int or count <= 0:
                raise ValueError("model file contains an invalid trigram count")
            trigram = (previous_two, previous, current)
            if trigram in trigram_counts:
                raise ValueError("model file contains duplicate trigram counts")
            trigram_counts[trigram] = count

        if not trained:
            if trigram_counts:
                raise ValueError("untrained model file contains learned counts")
            return model

        unigram_counts: Counter[int] = Counter()
        bigram_counts: Counter[tuple[int, int]] = Counter()
        for (_, previous, current), count in trigram_counts.items():
            unigram_counts[current] += count
            bigram_counts[previous, current] += count
        model._set_fitted_counts(unigram_counts, bigram_counts, trigram_counts)
        return model

    def conditional_probability(
        self, token_id: int, history_ids: Sequence[int] = ()
    ) -> float:
        """Return ``P(token_id | history_ids)`` using up to two history IDs."""
        self._require_trained()
        self.tokenizer._validate_id(token_id)
        if token_id == self.tokenizer.bos_id:
            raise ValueError("the BOS token cannot be predicted")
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

    def score_texts(
        self, texts: Iterable[str], drop_oov: bool = False
    ) -> tuple[list[float], int]:
        """Score multiple raw-text sentences, tracking OOV tokens.

        Returns a ``(scores, dropped_count)`` tuple.  When *drop_oov* is
        true, tokens not in the vocabulary are removed from each sentence
        before scoring and are counted in *dropped_count* instead of being
        reported as out-of-vocabulary.
        """
        self._require_trained()
        vocab = self.tokenizer._vocabulary_set
        oov = self._testing_oov_tokens
        dropped = 0
        scores: list[float] = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("each text must be a string")
            tokens = list(self.tokenizer.tokenize(text))
            if drop_oov:
                kept = [t for t in tokens if t in vocab]
                dropped += len(tokens) - len(kept)
                scores.append(self.score_ids(self.tokenizer.encode(kept)))
            else:
                for token in tokens:
                    if token not in vocab:
                        oov[token] += 1
                scores.append(self.score_text(text))
        return scores, dropped

    @property
    def training_oov_tokens(self) -> Mapping[str, int]:
        """Out-of-vocabulary token counts seen during training."""
        return MappingProxyType(self._training_oov_tokens)

    @property
    def testing_oov_tokens(self) -> Mapping[str, int]:
        """Out-of-vocabulary token counts seen during ``score_texts``."""
        return MappingProxyType(self._testing_oov_tokens)

    def pruned(self, min_count: int) -> TrigramLanguageModel:
        """Return a new model with trigrams below *min_count* removed.

        Trigrams with counts less than *min_count* are dropped, the derived
        bigram/unigram counts and all smoothing statistics are recalculated.
        The original model is left unchanged.
        """
        if min_count < 1:
            raise ValueError("min_count must be at least 1")

        pruned_trigrams = Counter(
            {t: c for t, c in self.trigram_counts.items() if c >= min_count}
        )

        # Derive bigram and unigram counts from pruned trigrams.
        pruned_bigrams: Counter[tuple[int, int]] = Counter()
        pruned_unigrams: Counter[int] = Counter()
        for (prev2, prev, curr), count in pruned_trigrams.items():
            pruned_bigrams[prev, curr] += count
            pruned_unigrams[curr] += count

        new_model = TrigramLanguageModel(
            tokenizer=self.tokenizer,
            fallback_discount=self.fallback_discount,
        )
        new_model._set_fitted_counts(
            pruned_unigrams, pruned_bigrams, pruned_trigrams
        )
        return new_model

    def _unigram_probability(self, token_id: int) -> float:
        if token_id == self.tokenizer.unk_id:
            count = float(self._continuation_unigram_counts.get(token_id, 0))
            if count == 0:
                return self._unk_backing_probability
        count = float(self._continuation_unigram_counts.get(token_id, 0))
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
]
