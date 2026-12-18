---
license: cc-by-4.0
language:
- en
- fr
- zh
task_categories:
- text-generation
- token-classification
size_categories:
- 10K<n<100K
pretty_name: Trilingual requests, with their answers as JSON
---

# Trilingual requests

49,563 short requests to a voice assistant, the same 16,521 ones said in **English, French and
Traditional Chinese** (as written in Taiwan), each with its answer as JSON: what the person
wants (the *intent*, one of 60) and the details (the *slots*, 55 kinds).

```json
{"id": "1", "language": "fr", "request": "réveille-moi à neuf heures du matin le vendredi",
 "intent": "alarm_set", "slots": {"time": ["neuf heures du matin"], "date": ["vendredi"]}}
```

These are the examples behind the model
[CaveMindLabs/trilingual-request-parser](https://huggingface.co/CaveMindLabs/trilingual-request-parser);
the code that prepares them is on
[GitHub](https://github.com/CaveMindLabs/trilingual-request-parser).

## Where they come from

From **MASSIVE**, by Amazon (Jack FitzGerald and colleagues, 2022,
[arXiv 2204.08582](https://arxiv.org/abs/2204.08582),
[AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive)), licence CC BY 4.0:
people who speak each language said again, in their own words, the English requests of the SLURP
dataset. What was changed here: three languages kept out of 52, and the marks inside the
sentences ("wake me up at [time : nine am]") turned into JSON. No request was removed or edited.

## The three files

| File | Requests | Use |
|---|---:|---|
| `train.jsonl` | 34,542 | the training |
| `dev.jsonl` | 6,099 | the choices made during the training (`check` marks the 600 requests read after each pass) |
| `test.jsonl` | 8,922 | the published scores only (`compare` marks the 1,500 requests that every model answered; `seen` marks a request that is also, word for word, in the training file) |

A request and its two translations are always in the same file.

## Worth knowing

- A slot always holds a list: about 3 requests in 100 name the same kind of detail twice.
- About a third of the requests have no detail at all.
- Short requests repeat: 0.7% of the English test requests, 5.0% of the French and 10.1% of the
  Chinese ones are also in the training file, word for word.
- The answers come from many annotators, who did not always agree: no model can reach 100%.
