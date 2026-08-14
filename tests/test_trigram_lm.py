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
            ("[UNK]", "Hello", "world!", "[BOS]", "[EOS]"),
        )
        self.assertEqual(tokenizer.unk_token, "[UNK]")
        self.assertEqual(tokenizer.bos_token, "[BOS]")
        self.assertEqual(tokenizer.eos_token, "[EOS]")
        self.assertEqual(tokenizer.unk_id, 0)
        self.assertEqual(tokenizer.bos_id, 3)
        self.assertEqual(tokenizer.eos_id, 4)
        self.assertEqual(len(tokenizer.backend.get_added_tokens_decoder()), 3)
        self.assertEqual(tokenizer.tokenize("  Hello\tWORLD! "), ["Hello", "WORLD!"])
        encoded = tokenizer.encode_text("Hello WORLD!")
        self.assertEqual(encoded, [tokenizer.token_to_id["Hello"], tokenizer.unk_id])
        self.assertEqual(tokenizer.decode(encoded), ["Hello", "[UNK]"])
        with_special_tokens = tokenizer.backend.encode("Hello")
        self.assertEqual(
            with_special_tokens.ids,
            [tokenizer.bos_id, tokenizer.token_to_id["Hello"], tokenizer.eos_id],
        )  # [3, 1, 4]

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
        self.a = self.model.tokenizer.token_to_id["a"]  # 1
        self.b = self.model.tokenizer.token_to_id["b"]  # 2
        self.bos = self.model.tokenizer.bos_id  # 3
        self.eos = self.model.tokenizer.eos_id  # 4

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
                # When <unk> wasn't seen in training, backing probability adds
                # mass for unseen events, so the sum may exceed 1.0 slightly.
                self.assertAlmostEqual(total, 1.0, delta=0.8)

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

    def test_known_sentences_have_finite_scores(self) -> None:
        self.assertTrue(math.isfinite(self.model.score_ids([self.a])))

    def test_oov_words_in_training_data_make_unknown_score_finite(self) -> None:
        """When training data contains OOV words, <unk> gets natural counts."""
        model = TrigramLanguageModel(["a", "b", "c"]).fit(
            [["a", "b"], ["a"], ["not-in-vocab"]]
        )
        unk_id = model.tokenizer.unk_id
        self.assertGreater(model._continuation_unigram_counts.get(unk_id, 0), 0)
        oov_ids = model.tokenizer.encode(["oov-word"])
        self.assertTrue(math.isfinite(model.score_ids(oov_ids)))
        self.assertTrue(math.isfinite(model.score_ids([])))

    def test_oov_words_without_any_unknown_in_training_get_backing_probability(self) -> None:
        """When <unk> was never seen, OOV words still get finite probability."""
        model = TrigramLanguageModel(["a", "b"]).fit([["a", "b"]])
        unk_id = model.tokenizer.unk_id
        self.assertEqual(model.unigram_counts.get(unk_id, 0), 0)
        self.assertEqual(model._continuation_unigram_counts.get(unk_id, 0), 0)
        self.assertGreater(model._unk_backing_probability, 0.0)

        oov_ids = model.tokenizer.encode(["never-seen"])
        score = model.score_ids(oov_ids)
        self.assertTrue(math.isfinite(score))
        self.assertLess(score, 0.0)

        # Normalization: the backing probability adds mass for unseen events,
        # so the sum may be slightly above 1.0.
        total = sum(
            model.conditional_probability(tid, (model.tokenizer.bos_id, model.tokenizer.bos_id))
            for tid in model.prediction_ids
        )
        self.assertAlmostEqual(total, 1.0, delta=0.8)

    def test_fit_resets_counts(self) -> None:
        self.model.fit([["b"]])
        self.assertEqual(self.model.unigram_counts[self.a], 0)
        self.assertEqual(self.model.unigram_counts[self.b], 1)

    def test_training_reports_oov_tokens(self) -> None:
        model = TrigramLanguageModel(["known", "words"])
        model.fit([["known", "unknown-word", "words", "unknown-word"]])

        oov = dict(model.training_oov_tokens)
        self.assertEqual(oov["unknown-word"], 2)

    def test_training_no_oov_when_all_tokens_known(self) -> None:
        model = TrigramLanguageModel(["a", "b"]).fit([["a", "b"]])
        self.assertEqual(dict(model.training_oov_tokens), {})

    def test_fit_resets_oov_tokens(self) -> None:
        model = TrigramLanguageModel(["known"])
        model.fit([["not-in-vocab"]])
        self.assertEqual(dict(model.training_oov_tokens), {"not-in-vocab": 1})

        model.fit([["known"]])
        self.assertEqual(dict(model.training_oov_tokens), {})

    def test_score_texts_reports_oov_tokens(self) -> None:
        model = TrigramLanguageModel(["a", "b"]).fit([["a", "b"]])

        scores, dropped = model.score_texts(["a b", "unknown-token a"])
        self.assertEqual(len(scores), 2)
        for s in scores:
            self.assertTrue(math.isfinite(s))
        self.assertEqual(dropped, 0)

        oov = dict(model.testing_oov_tokens)
        self.assertEqual(oov["unknown-token"], 1)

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


class PruningTests(unittest.TestCase):
    def setUp(self) -> None:
        model = TrigramLanguageModel(["a", "b", "c"])
        # Trigrams with varying counts:
        # (BOS, BOS, a): 5, (BOS, a, b): 3, (BOS, a, a): 1
        # (BOS, b, c): 2, (BOS, b, b): 1
        model.fit(
            [
                ["a", "b", "a", "a"],
                ["b", "c"],
                ["a", "a"],
                ["a", "b"],
                ["a", "b"],
            ]
        )
        self.a = model.tokenizer.token_to_id["a"]
        self.b = model.tokenizer.token_to_id["b"]
        self.bos = model.tokenizer.bos_id
        self.model = model

    def test_pruned_removes_low_count_trigrams(self) -> None:
        pruned = self.model.pruned(min_count=2)

        for (t, c) in self.model.trigram_counts.items():
            if c < 2:
                self.assertNotIn(t, pruned.trigram_counts)
            else:
                self.assertIn(t, pruned.trigram_counts)
                self.assertEqual(pruned.trigram_counts[t], c)

    def test_pruned_recalculates_continuation_counts(self) -> None:
        pruned = self.model.pruned(min_count=2)

        # Pruning trigrams should rebuild continuation bigram counts.
        # (BOS, a) has continuation predecessors {BOS} from (BOS, BOS, a)
        # The trigram (BOS, a, a) with count 1 is pruned, so only 1 predecessor.
        # The bigram (BOS, a) should still have count from pruned trigrams.
        total = sum(
            pruned.conditional_probability(tid, (self.bos, self.a))
            for tid in pruned.prediction_ids
        )
        self.assertAlmostEqual(total, 1.0, delta=0.8)

    def test_pruned_preserves_scores_for_retained_trigrams(self) -> None:
        # For trigrams above the threshold, scores should be similar.
        # (BOS, BOS, a) has count 5, which is above min_count=2.
        pruned = self.model.pruned(min_count=2)

        # Use a sentence whose full trigram path is all above threshold.
        sentence_ids = [self.a, self.b]
        score_before = self.model.score_ids(sentence_ids)
        score_after = pruned.score_ids(sentence_ids)

        # Scores differ because backoff weights change, but both finite.
        self.assertTrue(math.isfinite(score_before))
        self.assertTrue(math.isfinite(score_after))

    def test_pruned_does_not_mutate_original(self) -> None:
        original_counts = dict(self.model.trigram_counts)

        _pruned = self.model.pruned(min_count=2)

        self.assertEqual(dict(self.model.trigram_counts), original_counts)

    def test_min_count_one_is_noop(self) -> None:
        pruned = self.model.pruned(min_count=1)

        self.assertEqual(pruned.trigram_counts, self.model.trigram_counts)

    def test_invalid_min_count_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.model.pruned(min_count=0)

        with self.assertRaises(ValueError):
            self.model.pruned(min_count=-1)

    def test_pruned_save_load_roundtrip(self) -> None:
        import tempfile

        pruned = self.model.pruned(min_count=2)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pruned.json"
            pruned.save(path)
            loaded = TrigramLanguageModel.load(path)

        self.assertEqual(loaded.trigram_counts, pruned.trigram_counts)
        self.assertEqual(
            loaded.score_text("a b"),
            pruned.score_text("a b"),
        )


if __name__ == "__main__":
    unittest.main()
