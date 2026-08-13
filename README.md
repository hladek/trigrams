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

The tokenizer preserves case and punctuation and splits on whitespace. Unknown
words map to `<unk>`. The model automatically adds two `<s>` tokens before each
sentence and one `</s>` token after it, so boundary tokens must not be supplied
to `fit()` or `score_ids()`.

Run the tests with:

```shell
python3 -m unittest discover -s tests -v
```
