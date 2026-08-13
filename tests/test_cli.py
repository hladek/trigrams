import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from main import build_vocabulary, main, read_sentences


class CommandLineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)
        self.training_file = self.directory / "train.txt"
        self.evaluation_file = self.directory / "evaluate.txt"
        self.training_file.write_text("the cat\nthe dog\n\n", encoding="utf-8")
        self.evaluation_file.write_text("the cat\nthe mouse\n", encoding="utf-8")

    def run_cli(self, *arguments: str) -> str:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(arguments)
        self.assertEqual(exit_code, 0)
        return output.getvalue()

    def test_reads_non_blank_lines_and_builds_ordered_vocabularies(self) -> None:
        sentences = read_sentences(self.training_file)

        self.assertEqual(sentences, ["the cat", "the dog"])
        self.assertEqual(
            build_vocabulary(sentences, "word"), ["the", "cat", "dog"]
        )
        self.assertEqual(
            build_vocabulary(["ab", "ac"], "character"), ["a", "b", "c"]
        )

    def test_word_cli_trains_and_evaluates(self) -> None:
        output = self.run_cli(str(self.training_file), str(self.evaluation_file))

        self.assertIn("Tokenization: word", output)
        self.assertIn("Vocabulary size: 6", output)
        self.assertIn("Training sentences: 2", output)
        self.assertIn("Evaluation sentences: 2", output)
        self.assertIn("Evaluation tokens (including EOS): 6", output)
        self.assertIn("Perplexity:", output)

    def test_character_cli_preserves_character_tokenization(self) -> None:
        output = self.run_cli(
            str(self.training_file),
            str(self.evaluation_file),
            "--tokenization",
            "character",
        )

        self.assertIn("Tokenization: character", output)
        self.assertIn("Evaluation tokens (including EOS): 18", output)

    def test_huggingface_cli_loads_existing_tokenizer(self) -> None:
        tokenizer = Tokenizer(
            WordLevel(
                {
                    "[UNK]": 0,
                    "the": 1,
                    "cat": 2,
                    "dog": 3,
                    "[CLS]": 4,
                    "[SEP]": 5,
                },
                unk_token="[UNK]",
            )
        )
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer_file = self.directory / "tokenizer.json"
        tokenizer.save(str(tokenizer_file))

        output = self.run_cli(
            str(self.training_file),
            str(self.evaluation_file),
            "--tokenization",
            "huggingface",
            "--tokenizer-file",
            str(tokenizer_file),
        )

        self.assertIn("Tokenization: huggingface", output)
        self.assertIn("Vocabulary size: 6", output)

    def test_huggingface_mode_requires_tokenizer_file(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(
                (
                    str(self.training_file),
                    str(self.evaluation_file),
                    "--tokenization",
                    "huggingface",
                )
            )


if __name__ == "__main__":
    unittest.main()
