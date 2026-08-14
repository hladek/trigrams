"""Command-line interface for training and evaluating the trigram model."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import WhitespaceSplit

from trigram_lm import TrigramLanguageModel


@dataclass(frozen=True)
class Evaluation:
    sentences: int
    tokens: int
    log10_probability: float
    dropped: int = 0

    @property
    def average_negative_log10_probability(self) -> float:
        return -self.log10_probability / self.tokens

    @property
    def perplexity(self) -> float:
        try:
            return 10**self.average_negative_log10_probability
        except OverflowError:
            return math.inf


def read_sentences(path: Path, encoding: str = "utf-8") -> list[str]:
    """Read non-blank lines from *path*, treating each as one sentence."""
    return [
        line
        for line in path.read_text(encoding=encoding).splitlines()
        if line.strip()
    ]


def read_jsonl_sentences(path: Path, encoding: str = "utf-8") -> list[str]:
    """Read non-blank JSONL lines from *path*, extracting the ``text`` key."""
    sentences: list[str] = []
    for lineno, raw in enumerate(path.read_text(encoding=encoding).splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if "text" not in obj:
            raise ValueError(f"{path}:{lineno}: missing 'text' key")
        sentences.append(obj["text"])
    return sentences


def build_vocabulary(sentences: Sequence[str], tokenization: str) -> list[str]:
    """Build an insertion-ordered word or character vocabulary."""
    if tokenization == "word":
        pre_tokenizer = WhitespaceSplit()
        tokenized = (
            (token for token, _ in pre_tokenizer.pre_tokenize_str(sentence))
            for sentence in sentences
        )
    elif tokenization == "character":
        tokenized = (iter(sentence) for sentence in sentences)
    else:
        raise ValueError("tokenization must be 'word' or 'character'")

    return list(dict.fromkeys(token for sentence in tokenized for token in sentence))


def evaluate(
    model: TrigramLanguageModel,
    sentences: Sequence[str],
    skip_oov: bool = False,
) -> Evaluation:
    """Score sentences and calculate corpus-level evaluation totals."""
    scores, dropped = model.score_texts(sentences, drop_oov=skip_oov)
    token_count = sum(len(model.tokenizer.encode_text(s)) + 1 for s in sentences)
    if skip_oov:
        token_count -= dropped
    log10_probability = sum(scores)
    return Evaluation(len(sentences), token_count, log10_probability, dropped)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trigrams",
        description=(
            "Train a trigram language model on one sentence-per-line text and "
            "evaluate it on another file."
        ),
    )
    parser.add_argument("train_file", type=Path, help="training text file")
    parser.add_argument("evaluation_file", type=Path, help="evaluation text file")
    parser.add_argument(
        "--tokenization",
        choices=("word", "character", "huggingface"),
        default="word",
        help="tokenization strategy (default: word)",
    )
    parser.add_argument(
        "--tokenizer-file",
        type=Path,
        help="tokenizer.json used with --tokenization huggingface",
    )
    parser.add_argument("--unk-token", help="existing tokenizer's unknown token")
    parser.add_argument("--bos-token", help="existing tokenizer's BOS token")
    parser.add_argument("--eos-token", help="existing tokenizer's EOS token")
    parser.add_argument(
        "--encoding", default="utf-8", help="input file encoding (default: utf-8)"
    )
    parser.add_argument(
        "--format",
        choices=("text", "jsonl"),
        default="text",
        help="input file format (default: text)",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="minimum trigram count to retain (default: 2)",
    )
    parser.add_argument(
        "--skip-oov",
        action="store_true",
        help="drop OOV tokens from sentences during training and evaluation",
    )
    return parser


def _build_model(
    args: argparse.Namespace, training_sentences: list[str]
) -> TrigramLanguageModel:
    if args.tokenization == "huggingface":
        if args.tokenizer_file is None:
            raise ValueError(
                "--tokenizer-file is required with --tokenization huggingface"
            )
        try:
            tokenizer = Tokenizer.from_file(str(args.tokenizer_file))
        except Exception as error:
            raise ValueError(
                f"could not load tokenizer file {args.tokenizer_file}: {error}"
            ) from error
        return TrigramLanguageModel(
            tokenizer=tokenizer,
            unk_token=args.unk_token,
            bos_token=args.bos_token,
            eos_token=args.eos_token,
        )

    if args.tokenizer_file is not None:
        raise ValueError(
            "--tokenizer-file can only be used with --tokenization huggingface"
        )

    vocabulary = build_vocabulary(training_sentences, args.tokenization)
    model_tokenization = (
        "whitespace" if args.tokenization == "word" else "character"
    )
    return TrigramLanguageModel(
        vocabulary,
        tokenization=model_tokenization,
        unk_token=args.unk_token,
        bos_token=args.bos_token,
        eos_token=args.eos_token,
    )


def _format_number(value: float) -> str:
    if math.isinf(value):
        return "infinity" if value > 0 else "-infinity"
    return f"{value:.12g}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    try:
        reader = read_jsonl_sentences if args.format == "jsonl" else read_sentences
        training_sentences = reader(args.train_file, args.encoding)
        evaluation_sentences = reader(args.evaluation_file, args.encoding)
        if not training_sentences:
            raise ValueError("training file contains no non-blank sentences")
        if not evaluation_sentences:
            raise ValueError("evaluation file contains no non-blank sentences")

        model = _build_model(args, training_sentences)
        model.fit_texts(training_sentences, drop_oov=args.skip_oov)
        model = model.pruned(args.min_count)
        result = evaluate(model, evaluation_sentences, skip_oov=args.skip_oov)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Tokenization: {args.tokenization}")
    print(f"Vocabulary size: {len(model.tokenizer)}")
    print(f"Training sentences: {len(training_sentences)}")
    print(f"Evaluation sentences: {result.sentences}")
    print(f"Evaluation tokens (including EOS): {result.tokens}")
    print(f"Total log10 probability: {_format_number(result.log10_probability)}")
    print(
        "Average negative log10 probability: "
        f"{_format_number(result.average_negative_log10_probability)}"
    )
    print(f"Perplexity: {_format_number(result.perplexity)}")

    if args.skip_oov and result.dropped:
        print(f"Dropped OOV tokens: {result.dropped}")
    elif not args.skip_oov:
        oov = dict(model.testing_oov_tokens)
        if oov:
            print(f"OOV tokens: {sum(oov.values())}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
