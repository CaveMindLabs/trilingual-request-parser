---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
datasets:
- AmazonScience/massive
- CaveMindLabs/trilingual-requests
language:
- en
- fr
- zh
pipeline_tag: text-generation
library_name: transformers
tags:
- intent-classification
- slot-filling
- structured-output
- json
- lora
---

# Trilingual request parser

A small language model (1.7 billion weights) that reads a short request in **English, French or
Traditional Chinese** and turns it into a clean instruction for software: what the person wants
(the *intent*) and the details (the *slots*), as JSON.

```text
mets du jazz dans le salon
{"intent": "play_music", "slots": {"music_genre": ["jazz"], "house_place": ["salon"]}}

what is the weather in paris tomorrow
{"intent": "weather_query", "slots": {"place_name": ["paris"], "date": ["tomorrow"]}}

幫我訂一張去台中的高鐵票
{"intent": "transport_ticket", "slots": {"place_name": ["台中"], "transport_type": ["高鐵"]}}
```

It knows 60 intents (alarms, calendar, email, lists, music, weather, transport, smart home ...)
and 55 kinds of details; `schema.json`, in this folder, names them all.

## How good it is

The same 500 requests in each language, from the part kept out of the training, and the share of
answers that are entirely right (the intent and every detail):

<!-- compare -->

| | English | French | Traditional Chinese | The three | Answers a program cannot read |
|---|---:|---:|---:|---:|---:|
| Before: the base model, told every name, the rules and 6 examples | 14.8% | 10.8% | 10.8% | 12.1% | 0.6% |
| Before, helped more: the 8 closest training requests as its examples | 56.0% | 47.6% | 48.8% | 50.8% | 0.7% |
| **After the training** | 69.8% | 65.4% | 62.4% | 65.9% | 0.0% |

<!-- end -->

On the whole test part of MASSIVE, 2,974 requests per language:

<!-- whole -->

| Language | Intent right | Details right (F1) | Whole answer right | The dataset's paper, whole answer |
|---|---:|---:|---:|---:|
| English | 89.6% | 81.7% | **72.9%** (± 1.6) | 72.5% (± 1.6) |
| French | 88.5% | 75.0% | **66.3%** (± 1.7) | 66.2% (± 1.7) |
| Traditional Chinese | 85.0% | 74.9% | **63.5%** (± 1.7) | 61.0% (± 1.8) |
| The three | 87.7% | 77.2% | **67.6%** (± 1.0) | |

<!-- end -->

The last column is the best model of the dataset's authors (mT5 Base, trained on the 51
languages at once), from their paper. Their count of the details goes word by word, ours goes
detail by detail: close, not identical.

## Use it

The request alone is enough: the model's own chat template adds the one sentence it was trained
with.

```python
from transformers import pipeline

parser = pipeline("text-generation", model="CaveMindLabs/trilingual-request-parser")
print(parser([{"role": "user", "content": "what is the weather in paris tomorrow"}])[0]["generated_text"][-1]["content"])
```

It works the same behind any server that speaks OpenAI's format (vLLM, for example): send the
request as the user's message, at temperature 0.

## How it was made

[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), fine-tuned with LoRA (rank 16) on the
34,542 training requests of three languages of
[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive), on the graphics card of a laptop
(RTX 4060, 8 GB). The code, every setting and the scripts that produced these tables are on
[GitHub](https://github.com/CaveMindLabs/trilingual-request-parser). The folder `adapter` holds the
learned weights alone.

## What it cannot do

- It only knows its 60 intents: a request outside them still gets one of them.
- It copies the details as they were said ("tomorrow", "neuf heures"): turning them into a date
  or a time is the next program's work.
- One request at a time, short, as one says it to an assistant; no conversation.
- Traditional Chinese as in Taiwan; Simplified Chinese was not tested.
- It makes mistakes: the tables say how often. Ask for a confirmation before anything that cannot
  be undone.

## Licence and credits

Apache 2.0, as the base model's. The data: MASSIVE, by Amazon (Jack FitzGerald and colleagues,
2022, [arXiv 2204.08582](https://arxiv.org/abs/2204.08582)), CC BY 4.0, itself built on SLURP.
