#!/usr/bin/env bash
# The whole road, from the data to a published folder, with a tiny untrained model, on the
# processor: proves that every step runs and that each one finds what the one before wrote.
#   docker compose run --rm -e CUDA_VISIBLE_DEVICES= lab bash tests/smoke.sh
set -euo pipefail
cd /work
REAL_HOME="${HF_HOME:-}"
export STORE=/tmp/store
python - <<'PY'
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from request_parser.settings import SETTINGS
tokenizer = AutoTokenizer.from_pretrained(SETTINGS["base"]["name"], revision=SETTINGS["base"]["revision"])
config = Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
Qwen3ForCausalLM(config).save_pretrained("/tmp/tiny")
tokenizer.save_pretrained("/tmp/tiny")
PY
python -m request_parser.prepare > /tmp/prepare.txt && tail -6 /tmp/prepare.txt
export BASE_MODEL=/tmp/tiny
for who in base base-nearest; do python -m request_parser.evaluate "$who" --limit 2 | tail -3; done
python -m request_parser.train --run smoke --rows 48 | tail -8
python -m request_parser.evaluate ours --run smoke --limit 3 | tail -3
python -m request_parser.release --run smoke
python -m request_parser.evaluate published --limit 3 | tail -3
python -m request_parser.ask "wake me up at nine" | head -3
echo "SMOKE: every step ran"
