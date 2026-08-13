import math
import unittest

from trigram_lm import TrigramLanguageModel, VocabularyTokenizer


class VocabularyTokenizerTests(unittest.TestCase):
    def test_tokenization_ids_oov_and_decode(self) -> None:
        tokenizer = VocabularyTokenizer(["Hello", "world!"])

        self.assertEqual(
            tokenizer.vocabulary,
            ("Hello", "world!", "<unk>", "<s>", "</s>"),
        )
        self.assertEqual(tokenizer.tokenize("  Hello\tWORLD! "), ["Hello", "WORLD!"])
        encoded = tokenizer.encode_text("Hello WORLD!")
        self.assertEqual(encoded, [tokenizer.token_to_id["Hello"], tokenizer.unk_id])
        self.assertEqual(tokenizer.decode(encoded), ["Hello", "<unk>"])

    def test_rejects_duplicate_vocabulary_and_explicit_boundaries(self) -> None:
        with self.assertRaises(ValueError):
            VocabularyTokenizer(["duplicate", "duplicate"])

        tokenizer = VocabularyTokenizer(["word"])
        with self.assertRaises(ValueError):
            tokenizer.encode(["<s>"])
        with self.assertRaises(ValueError):
            tokenizer.encode(["</s>"])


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
