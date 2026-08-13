# Trigrams

`Trigrams` is a pure-Python trigram language model and evaluation CLI for
scoring text with modified Kneser--Ney smoothing. It works with Hugging Face
`tokenizers`, including existing `tokenizer.json` files and their vocabulary
IDs, so it can be used with your current tokenization pipeline.

`trigram_lm.py` contains an in-memory trigram language model with a fixed
integer vocabulary and interpolated modified Kneser--Ney smoothing.

```python
from trigram_lm import TrigramLanguageModel

model = TrigramLanguageModel(["the", "cat", "sat"])
model.fit([["the", "cat", "sat"], ["the", "cat"]])

token_ids = model.tokenizer.encode_text("the cat")
log10_probability = model.score_ids(token_ids)
```

Save a trained model to a portable JSON file and load it again without
retraining:

```python
model.save("model.json")
restored_model = TrigramLanguageModel.load("model.json")
log10_probability = restored_model.score_text("the cat")
```

The saved file includes the tokenizer, special-token configuration, smoothing
parameters, and learned counts. Untrained models can also be saved and loaded.

Tokenization defaults to splitting on whitespace while preserving case and
punctuation. Character tokenization can be selected when constructing either a
tokenizer or a model:

```python
model = TrigramLanguageModel(
    ["c", "a", "t", " "],
    tokenization="character",
)
token_ids = model.tokenizer.encode_text("a cat")
```

Both built-in modes use a Hugging Face `WordLevel` tokenizer. Character
tokenization preserves every character, including whitespace. Unknown tokens
map to `[UNK]`. The model automatically adds two `[BOS]` tokens before each
sentence and one `[EOS]` token after it, so boundary tokens must not be supplied
to `fit()` or `score_ids()`.

An existing Hugging Face `tokenizers.Tokenizer` can also be used directly:

```python
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("tokenizer.json")
model = TrigramLanguageModel(
    tokenizer=tokenizer,
    unk_token="[UNK]",
    bos_token="[CLS]",
    eos_token="[SEP]",
)
model.fit_texts(["the cat sat", "the cat"])
log10_probability = model.score_text("the cat")
```

The existing tokenizer and its vocabulary IDs are preserved. Common
`[CLS]`/`[SEP]`, `[BOS]`/`[EOS]`, and `<s>`/`</s>` pairs are detected
automatically; explicit names support other conventions. Automatic
special-token post-processing is disabled because the trigram model supplies
its own sentence boundaries.

Run the tests with:

```shell
python3 -m unittest discover -s tests -v
```

## Command line

Train on one text file and evaluate another in a single command. Each non-blank
line is treated as a sentence:

```shell
trigrams train.txt evaluation.txt --tokenization word
trigrams train.txt evaluation.txt --tokenization character
```

Use an existing Hugging Face `tokenizer.json` with:

```shell
trigrams train.txt evaluation.txt \
  --tokenization huggingface \
  --tokenizer-file tokenizer.json
```

Common special-token conventions are detected automatically. For other
tokenizers, pass `--unk-token`, `--bos-token`, and `--eos-token`. The output
includes corpus log probability, average negative log probability, and
perplexity; token totals include one predicted EOS token per sentence.
