import math
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from trigram_lm import (
    HuggingFaceTokenizer,
    TrigramLanguageModel,
)


class HuggingFaceTokenizerTests(unittest.TestCase):
    def test_tokenization_ids_oov_and_decode(self) -> None:
        tokenizer = HuggingFaceTokenizer(["Hello", "world!"])

        self.assertEqual(tokenizer.tokenization, "whitespace")
        self.assertEqual(
            tokenizer.vocabulary,
            ("Hello", "world!", "[UNK]", "[BOS]", "[EOS]"),
        )
        self.assertEqual(tokenizer.unk_token, "[UNK]")
        self.assertEqual(tokenizer.bos_token, "[BOS]")
        self.assertEqual(tokenizer.eos_token, "[EOS]")
        self.assertEqual(len(tokenizer.backend.get_added_tokens_decoder()), 3)
        self.assertEqual(tokenizer.tokenize("  Hello\tWORLD! "), ["Hello", "WORLD!"])
        encoded = tokenizer.encode_text("Hello WORLD!")
        self.assertEqual(encoded, [tokenizer.token_to_id["Hello"], tokenizer.unk_id])
        self.assertEqual(tokenizer.decode(encoded), ["Hello", "[UNK]"])
        with_special_tokens = tokenizer.backend.encode("Hello")
        self.assertEqual(
            with_special_tokens.ids,
            [tokenizer.bos_id, tokenizer.token_to_id["Hello"], tokenizer.eos_id],
        )

    def test_character_tokenization_preserves_whitespace(self) -> None:
        tokenizer = HuggingFaceTokenizer(
            ["H", "i", " ", "\t"], tokenization="character"
        )

        self.assertEqual(tokenizer.tokenize("Hi \t!"), ["H", "i", " ", "\t", "!"])
        self.assertEqual(
            tokenizer.encode_text("Hi!"),
            [
                tokenizer.token_to_id["H"],
                tokenizer.token_to_id["i"],
                tokenizer.unk_id,
            ],
        )

    def test_rejects_unknown_tokenization_strategy(self) -> None:
        with self.assertRaises(ValueError):
            HuggingFaceTokenizer(["word"], tokenization="words")  # type: ignore[arg-type]

    def test_rejects_duplicate_vocabulary_and_explicit_boundaries(self) -> None:
        with self.assertRaises(ValueError):
            HuggingFaceTokenizer(["duplicate", "duplicate"])

        tokenizer = HuggingFaceTokenizer(["word"])
        with self.assertRaises(ValueError):
            tokenizer.encode(["[BOS]"])
        with self.assertRaises(ValueError):
            tokenizer.encode(["[EOS]"])

    def setUp(self) -> None:
        self.backend = Tokenizer(
            WordLevel(
                {
                    "[UNK]": 0,
                    "hello": 1,
                    "world": 2,
                    "[CLS]": 3,
                    "[SEP]": 4,
                },
                unk_token="[UNK]",
            )
        )
        self.backend.pre_tokenizer = Whitespace()
        self.backend.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]",
            special_tokens=[("[CLS]", 3), ("[SEP]", 4)],
        )

    def test_wraps_existing_tokenizer_without_modifying_it(self) -> None:
        tokenizer = HuggingFaceTokenizer(self.backend)

        self.assertEqual(tokenizer.tokenization, "huggingface")
        self.assertIs(tokenizer.backend, self.backend)
        self.assertEqual(tokenizer.tokenize("hello missing"), ["hello", "[UNK]"])
        self.assertEqual(tokenizer.encode_text("hello world"), [1, 2])
        self.assertEqual(tokenizer.decode([1, 2]), ["hello", "world"])
        self.assertEqual(tokenizer.unk_id, 0)
        self.assertEqual(tokenizer.bos_id, 3)
        self.assertEqual(tokenizer.eos_id, 4)
        self.assertEqual(self.backend.get_vocab_size(), 5)

    def test_model_can_train_and_score_raw_text(self) -> None:
        model = TrigramLanguageModel(tokenizer=self.backend)
        model.fit_texts(["hello world", "hello"])

        self.assertIsInstance(model.tokenizer, HuggingFaceTokenizer)
        self.assertTrue(math.isfinite(model.score_text("hello world")))
        self.assertEqual(model.unigram_counts[model.tokenizer.token_to_id["hello"]], 2)

    def test_tokenizer_can_be_passed_positionally(self) -> None:
        model = TrigramLanguageModel(self.backend)
        self.assertEqual(model.tokenizer.encode_text("hello world"), [1, 2])

    def test_existing_tokenizer_accepts_explicit_special_tokens(self) -> None:
        backend = Tokenizer(
            WordLevel(
                {"<?>": 0, "hello": 1, "<begin>": 2, "<end>": 3},
                unk_token="<?>",
            )
        )
        backend.pre_tokenizer = Whitespace()

        tokenizer = HuggingFaceTokenizer(
            backend,
            unk_token="<?>",
            bos_token="<begin>",
            eos_token="<end>",
        )

        self.assertEqual(tokenizer.unk_id, 0)
        self.assertEqual(tokenizer.bos_id, 2)
        self.assertEqual(tokenizer.eos_id, 3)


class TrigramLanguageModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = TrigramLanguageModel(["a", "b", "unused"])
        self.model.fit([["a", "b"], ["a"]])
        self.a = self.model.tokenizer.token_to_id["a"]
        self.b = self.model.tokenizer.token_to_id["b"]
        self.bos = self.model.tokenizer.bos_id
        self.eos = self.model.tokenizer.eos_id

    def test_counts_include_automatic_boundaries(self) -> None:
        self.assertEqual(self.model.unigram_counts[self.a], 2)
        self.assertEqual(self.model.unigram_counts[self.b], 1)
        self.assertEqual(self.model.unigram_counts[self.eos], 2)
        self.assertEqual(self.model.bigram_counts[self.bos, self.a], 2)
        self.assertEqual(self.model.trigram_counts[self.bos, self.bos, self.a], 2)
        self.assertEqual(self.model.trigram_counts[self.bos, self.a, self.b], 1)
        self.assertEqual(self.model.trigram_counts[self.bos, self.a, self.eos], 1)

    def test_training_oov_words_are_counted_as_unknown(self) -> None:
        model = TrigramLanguageModel(["known"]).fit([["not-in-vocabulary"]])
        self.assertEqual(model.unigram_counts[model.tokenizer.unk_id], 1)

    def test_model_exposes_configured_character_tokenizer(self) -> None:
        model = TrigramLanguageModel(["a", "b"], tokenization="character")
        self.assertEqual(model.tokenizer.tokenization, "character")
        self.assertEqual(model.tokenizer.tokenize("ab"), ["a", "b"])

    def test_probabilities_are_normalized_for_seen_and_unseen_contexts(self) -> None:
        histories = [(), (self.a,), (self.bos, self.a), (self.b, self.a)]
        for history in histories:
            with self.subTest(history=history):
                total = sum(
                    self.model.conditional_probability(token_id, history)
                    for token_id in self.model.prediction_ids
                )
                self.assertAlmostEqual(total, 1.0, places=12)

    def test_score_is_sum_of_base_10_conditionals(self) -> None:
        expected = math.log10(
            self.model.conditional_probability(self.a, (self.bos, self.bos))
        )
        expected += math.log10(
            self.model.conditional_probability(self.b, (self.bos, self.a))
        )
        expected += math.log10(
            self.model.conditional_probability(self.eos, (self.a, self.b))
        )
        self.assertAlmostEqual(self.model.score_ids([self.a, self.b]), expected)

    def test_known_oov_and_empty_sentences_have_finite_scores(self) -> None:
        unknown = self.model.tokenizer.encode(["missing"])
        self.assertTrue(math.isfinite(self.model.score_ids([self.a])))
        self.assertTrue(math.isfinite(self.model.score_ids(unknown)))
        self.assertTrue(math.isfinite(self.model.score_ids([])))

    def test_fit_resets_counts(self) -> None:
        self.model.fit([["b"]])
        self.assertEqual(self.model.unigram_counts[self.a], 0)
        self.assertEqual(self.model.unigram_counts[self.b], 1)

    def test_save_and_load_preserve_trained_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.json"
            self.model.save(model_path)
            restored = TrigramLanguageModel.load(model_path)

        self.assertTrue(restored.is_trained)
        self.assertEqual(restored.tokenizer.vocabulary, self.model.tokenizer.vocabulary)
        self.assertEqual(
            restored.tokenizer.tokenization, self.model.tokenizer.tokenization
        )
        self.assertEqual(restored.unigram_counts, self.model.unigram_counts)
        self.assertEqual(restored.bigram_counts, self.model.bigram_counts)
        self.assertEqual(restored.trigram_counts, self.model.trigram_counts)
        self.assertEqual(restored.score_text("a b"), self.model.score_text("a b"))

    def test_save_and_load_preserve_character_tokenization_and_configuration(
        self,
    ) -> None:
        model = TrigramLanguageModel(
            ["a", "b", " "],
            tokenization="character",
            unk_pseudocount=0.5,
            fallback_discount=0.6,
        ).fit_texts(["a b", "ab"])

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "character-model.json"
            model.save(model_path)
            restored = TrigramLanguageModel.load(model_path)

        self.assertEqual(restored.tokenizer.tokenization, "character")
        self.assertEqual(restored.tokenizer.tokenize("a b"), ["a", " ", "b"])
        self.assertEqual(restored.unk_pseudocount, 0.5)
        self.assertEqual(restored.fallback_discount, 0.6)
        self.assertEqual(restored.score_text("a b"), model.score_text("a b"))

    def test_save_and_load_preserve_untrained_state(self) -> None:
        model = TrigramLanguageModel(["a"])
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "untrained-model.json"
            model.save(model_path)
            restored = TrigramLanguageModel.load(model_path)

        self.assertFalse(restored.is_trained)
        with self.assertRaises(RuntimeError):
            restored.score_text("a")

    def test_invalid_input_and_unfitted_model_raise(self) -> None:
        unfitted = TrigramLanguageModel(["a"])
        with self.assertRaises(RuntimeError):
            unfitted.score_ids([])
        with self.assertRaises(ValueError):
            self.model.score_ids([len(self.model.tokenizer)])
        with self.assertRaises(ValueError):
            self.model.score_ids([self.eos])
        with self.assertRaises(TypeError):
            self.model.fit(["not tokenized"])


if __name__ == "__main__":
    unittest.main()
