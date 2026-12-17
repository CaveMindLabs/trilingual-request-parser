"""What each model is told.

Ours needs one short sentence: it has learned the names by heart. The base model cannot guess
them, so it gets all of them, the rules, and examples: the comparison has to be fair.
"""

import json

INSTRUCTION = "Turn the request into JSON: the intent and its slots."

# The published model's own chat template. A program sends the request alone, as a user's
# message, and gets the JSON; the instruction is added here. Everything is inside one
# expression because the template tools drop a newline left bare at the end.
CHAT_TEMPLATE = (
    "{%- set request = messages | selectattr('role', 'equalto', 'user') | list | last -%}"
    "{{- '<|im_start|>system\\n" + INSTRUCTION + "<|im_end|>\\n<|im_start|>user\\n'"
    " + (request.content | trim) + '<|im_end|>\\n<|im_start|>assistant\\n' -}}"
)
END = "<|im_end|>"


def ours(request: str) -> str:
    return f"<|im_start|>system\n{INSTRUCTION}{END}\n<|im_start|>user\n{request.strip()}{END}\n<|im_start|>assistant\n"


def for_the_base_model(request: str, intents: list[str], slot_names: list[str], examples: list[dict]) -> list[dict]:
    rules = (
        "You turn a short request, in English, French or Traditional Chinese, into one line of JSON for a program.\n"
        'The shape is always: {"intent": "<one intent>", "slots": {"<slot name>": ["<words copied from the request>"]}}\n'
        "- intent: exactly one name of this list: " + ", ".join(intents) + ".\n"
        "- slots: the details the request gives, each under one name of this list: " + ", ".join(slot_names) + ".\n"
        "- A value is copied from the request, word for word, in its own language. It is never translated nor changed.\n"
        "- A request without details has empty slots: {}.\n"
        "Answer with the JSON only."
    )
    messages = [{"role": "system", "content": rules}]
    for example in examples:
        messages.append({"role": "user", "content": example["request"]})
        messages.append({"role": "assistant", "content": json.dumps({"intent": example["intent"], "slots": example["slots"]}, ensure_ascii=False)})
    return messages + [{"role": "user", "content": request}]
