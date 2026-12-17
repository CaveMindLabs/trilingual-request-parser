# Trilingual request parser

A small language model that reads a short request in **English, French or Traditional
Chinese** and turns it into a clean instruction for software: what the person wants (the
*intent*) and the details (the *slots*), as JSON that a program can use as it is.

| Request | Answer |
|---|---|
| wake me up at nine am on friday | `{"intent": "alarm_set", "slots": {"time": ["nine am"], "date": ["friday"]}}` |
| réveille-moi à neuf heures du matin le vendredi | `{"intent": "alarm_set", "slots": {"time": ["neuf heures du matin"], "date": ["vendredi"]}}` |
| 禮拜五早上九點叫醒我 | `{"intent": "alarm_set", "slots": {"date": ["禮拜五"], "time": ["早上九點"]}}` |

It is [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), fine-tuned in one hour on a laptop's
graphics card (RTX 4060, 8 GB), on the three languages of Amazon's
[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) dataset. The trained model:
[CaveMindLabs/trilingual-request-parser](https://huggingface.co/CaveMindLabs/trilingual-request-parser).

## Results

### Was the training worth it?

The same 500 requests in each language, which training never saw, and the share of answers that
are **entirely right**: the intent, and every detail.

<!-- compare -->

<!-- end -->

The base model is not left alone with the question: it is given the 60 intents, the 55 names of
details, the rules and examples.

### Against the dataset's own authors

The whole test part of MASSIVE, 2,974 requests per language:

<!-- whole -->

<!-- end -->

The last column is their best model, mT5 Base, trained on the 51 languages at once
([their paper](https://arxiv.org/abs/2204.08582), table 7). Ours learned three languages only.
Their count of the details goes word by word, ours goes detail by detail: close, not identical.

### What it gets wrong

Of 8,922 answers, all are valid JSON. 1,094 have the wrong intent, and 1,798 have the right
intent but a detail missing, added or cut differently. 10 answers use an intent that is not in
the list, and 15 a name of detail that is not: [schema.json](schema.json) lists the right ones,
and a server that can hold a model to a schema removes these two cases.

Many of the mistakes are cases where two people would not agree either:

| Request | The dataset says | The model says |
|---|---|---|
| how long will it take to travel to japan from south korea | `qa_factoid` (a question of fact) | `transport_query` |
| combien vaut le dollar américain par rapport à la livre sterling | currency: "dollar" | currency: "dollar américain" |
| 別讓我忘記我要買禮物給我妹妹 | a relation: "妹妹" | an event: "買禮物給我妹妹" |
| mild or heavy weather | two details: "mild", "heavy" | one detail: "mild or heavy" |

Others are plain mistakes: the single word "veganism" came back as a recipe, with a detail called
`diet_type`, a name that does not exist. And some are the data's own: "do i need a brolly today"
asks for an umbrella in English, and for a car in Chinese.

Short requests repeat in everyday speech, so 0.7% of the English test requests, 5.0% of the
French and 10.1% of the Chinese ones are also, word for word, among the training ones. Without
them the whole answer is right for 72.7%, 65.0% and 61.5%.

## Use the model

```python
from transformers import pipeline

parser = pipeline("text-generation", model="CaveMindLabs/trilingual-request-parser")
answer = parser([{"role": "user", "content": "what is the weather in paris tomorrow"}])
print(answer[0]["generated_text"][-1]["content"])
```

The request alone is enough: the model's chat template adds the one sentence it was trained
with. Behind a server that speaks OpenAI's format, send the request as the user's message, at
temperature 0.

## Do it all again

You need Docker, an NVIDIA card with 8 GB of memory and about 15 GB of disk.

```bash
git clone https://github.com/gildasZ/trilingual-request-parser.git
cd trilingual-request-parser
docker compose build
```

Each step is one command, after `docker compose run --rm lab`:

| Step | Command | On the laptop |
|---|---|---|
| The tests | `python -m unittest` | seconds |
| The data | `python -m request_parser.prepare` | seconds |
| The base model, before any training | `python -m request_parser.evaluate base` | 8 minutes |
| The same, helped by the closest examples | `python -m request_parser.evaluate base-nearest` | 8 minutes |
| The training | `python -m request_parser.train --run first` | 61 minutes |
| The trained model, on the whole test | `python -m request_parser.evaluate ours --run first` | 4 minutes |
| The folder to publish | `python -m request_parser.release --run first` | 1 minute |
| The tables above | `python -m request_parser.report` | seconds |

Without training anything, to use the published model or to check the figures above:

| Step | Command |
|---|---|
| The model and the examples, from Hugging Face | `python -m request_parser.sync pull` |
| One request | `python -m request_parser.ask "réveille-moi vendredi à neuf heures"` |
| The whole test again | `python -m request_parser.evaluate published` |

The heavy files land in the folder `store`, never in git. Training again from zero gives very
close figures, not identical ones: graphics cards round differently.

## How it was made

- **The data** is used as it is: 11,514 training requests per language, the marks in the
  sentences turned into JSON. A request and its translations are always in the same part, so a
  test request was never seen in another language.
- **The method** is LoRA: the base model's weights stay as they are, and 17 million small added
  ones learn the task. Only the answer counts in the loss, not the request.
- **What the model is told** is one short sentence. The 60 intents and the 55 names are not in
  it: the model learned them.
- **The choices** (three passes, the third kept) were made on the development part. The test part
  was used once, at the end.
- **The memory** was the limit. LoRA's usual dropout added half a gigabyte at the peak, enough to
  spill over the card: without it, the same steps went 1.5 times as fast.

Every setting, the exact versions of the data and of the base model, and the random seed are in
[settings.toml](settings.toml); the libraries' versions are in [requirements.txt](requirements.txt).

## Licence and credits

The code and the model: Apache 2.0, as the base model's. The data: MASSIVE, by Amazon (Jack
FitzGerald and colleagues, 2022, [arXiv 2204.08582](https://arxiv.org/abs/2204.08582)), CC BY
4.0, itself built on SLURP.
