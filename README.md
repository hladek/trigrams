# tokeneval

`trigram_lm.py` contains an in-memory trigram language model with a fixed
integer vocabulary and interpolated modified Kneser--Ney smoothing.

```python
from trigram_lm import TrigramLanguageModel

model = TrigramLanguageModel(["the", "cat", "sat"])
model.fit([["the", "cat", "sat"], ["the", "cat"]])

token_ids = model.tokenizer.encode_text("the cat")
log10_probability = model.score_ids(token_ids)
```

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

Character tokenization preserves every character, including whitespace.
Unknown tokens map to `<unk>`. The model automatically adds two `<s>` tokens
before each sentence and one `</s>` token after it, so boundary tokens must not
be supplied to `fit()` or `score_ids()`.

An existing Hugging Face `tokenizers.Tokenizer` can also be used directly:

```python
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("tokenizer.json")
model = TrigramLanguageModel(tokenizer=tokenizer)
model.fit_texts(["the cat sat", "the cat"])
log10_probability = model.score_text("the cat")
```

The existing tokenizer and its vocabulary IDs are preserved. Its automatic
special-token post-processing is disabled because the trigram model supplies
its own sentence boundaries.

Run the tests with:

```shell
python3 -m unittest discover -s tests -v
```
