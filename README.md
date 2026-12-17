# Trilingual request parser

A small language model that reads a short request in **English, French or Traditional
Chinese** and turns it into a clean instruction for software: what the person wants (the
*intent*) and the details (the *slots*), as JSON.

> Work in progress: the code is here, the results and the model come next.

```json
{"intent": "alarm_set", "slots": {"date": ["vendredi"], "time": ["neuf heures"]}}
```

It is [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), fine-tuned with LoRA on a laptop's
graphics card, on the three languages of Amazon's
[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) dataset.

## Results

On requests that training never saw. The same 500 requests in each language, and the share of
answers that are entirely right (the intent and every detail):

<!-- compare -->

<!-- end -->

The trained model on the whole test part, 2,974 requests per language:

<!-- whole -->

<!-- end -->

## Run it yourself

You need Docker, an NVIDIA card with 8 GB of memory and about 10 GB of disk.

```bash
git clone https://github.com/gildasZ/trilingual-request-parser.git
cd trilingual-request-parser
docker compose build
```

| Step | Command, after `docker compose run --rm lab` |
|---|---|
| The tests | `python -m unittest` |
| The data | `python -m request_parser.prepare` |
| The base model, before any training | `python -m request_parser.evaluate base` |
| The same, with the closest examples | `python -m request_parser.evaluate base-nearest` |
| The training | `python -m request_parser.train --run first` |
| The trained model | `python -m request_parser.evaluate ours --run first` |
| The tables above | `python -m request_parser.report` |

To use the trained model without training it, or to check the published figures:

| Step | Command, after `docker compose run --rm lab` |
|---|---|
| The model and the examples, from Hugging Face | `python -m request_parser.sync pull` |
| One request | `python -m request_parser.ask "réveille-moi vendredi à neuf heures"` |
| The whole test again | `python -m request_parser.evaluate published` |

Every choice (the exact versions of the data and of the base model, the training's settings,
the random seed) is in [settings.toml](settings.toml); the libraries' versions are in
[requirements.txt](requirements.txt).

## Licence and credits

The code and the model: Apache 2.0, as the base model's. The data: MASSIVE, by Amazon (Jack
FitzGerald and colleagues, 2022, [arXiv 2204.08582](https://arxiv.org/abs/2204.08582)), CC BY
4.0, itself built on SLURP.
