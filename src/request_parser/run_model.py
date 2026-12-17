"""Loads a model and gets its answers, many requests at a time."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .prompt import END
from .settings import base


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(adapter: str | None = None, folder: str | None = None):
    """The base model; with `adapter`, what the training added to it; or a ready model in `folder`."""
    kind = torch.bfloat16 if device() == "cuda" else torch.float32
    where = {"pretrained_model_name_or_path": folder} if folder else base()
    tokenizer = AutoTokenizer.from_pretrained(**where)
    model = AutoModelForCausalLM.from_pretrained(**where, dtype=kind).to(device())
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval(), tokenizer


@torch.inference_mode()
def answers(model, tokenizer, prompts: list[str], batch: int = 64, longest: int = 220, say=None) -> list[str]:
    """One answer per prompt, in the same order. Always the likeliest word: the same each time."""
    end = tokenizer.convert_tokens_to_ids(END)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end
    plan = GenerationConfig(do_sample=False, max_new_tokens=longest, eos_token_id=end, pad_token_id=pad)
    tokens = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -len(tokens[i]))
    found = [""] * len(prompts)
    for start in range(0, len(order), batch):
        part = order[start : start + batch]
        width = max(len(tokens[i]) for i in part)
        ids = torch.full((len(part), width), pad, dtype=torch.long)
        mask = torch.zeros((len(part), width), dtype=torch.long)
        for line, i in enumerate(part):
            ids[line, width - len(tokens[i]) :] = torch.tensor(tokens[i])
            mask[line, width - len(tokens[i]) :] = 1
        out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), generation_config=plan)
        for i, text in zip(part, tokenizer.batch_decode(out[:, width:], skip_special_tokens=True)):
            found[i] = text
        if say:
            say(min(start + batch, len(order)), len(order))
    return found
