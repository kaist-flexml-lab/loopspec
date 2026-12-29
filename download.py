import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

MODELS = [
    ("ByteDance", "Ouro-1.4B"),
    ("ByteDance", "Ouro-1.4B-Thinking"),
    ("ByteDance", "Ouro-2.6B"),
    ("ByteDance", "Ouro-2.6B-Thinking"),
    ("smcleish", "Recurrent-Llama-3.2-train-recurrence-32"),
    ("smcleish", "Recurrent-TinyLlama-3T-train-recurrence-32"),
    ("smcleish", "Recurrent-OLMo-2-0425-train-recurrence-32"),
    ("nvidia", "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"),
]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def fix_raven_token_ids(directory):
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer_config = read_json(directory / "tokenizer_config.json")
    ids = {}
    for name in ("bos", "eos", "pad"):
        token = tokenizer_config.get(f"{name}_token")
        if isinstance(token, dict):
            token = token["content"]
        ids[f"{name}_token_id"] = None if token is None else tokenizer.token_to_id(token)
    for file in ("config.json", "generation_config.json"):
        path = directory / file
        if path.exists():
            write_json(path, {**read_json(path), **ids})


def fix_ouro_think_tokens(directory):
    think = ("<think>", "</think>")
    path = directory / "tokenizer.json"
    tokenizer = read_json(path)
    for token in tokenizer["added_tokens"]:
        if token["content"] in think:
            token["special"] = False
    write_json(path, tokenizer)
    for file in ("tokenizer_config.json", "special_tokens_map.json"):
        path = directory / file
        if not path.exists():
            continue
        config = read_json(path)
        for token in config.get("added_tokens_decoder", {}).values():
            if token["content"] in think:
                token["special"] = False
        if "additional_special_tokens" in config:
            config["additional_special_tokens"] = [
                token for token in config["additional_special_tokens"]
                if (token["content"] if isinstance(token, dict) else token) not in think
            ]
        write_json(path, config)


OURO_THINKING_CHAT_TEMPLATE = (
    "{%- set ns = namespace(last_user=-1) -%}"
    "{%- for message in messages -%}{%- if message.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}{%- endfor -%}"
    "{%- if messages[0]['role'] == 'system' -%}"
    "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
    "{%- else -%}{{- '<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n' }}{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'system' and loop.first -%}{# Skip #}"
    "{%- else -%}"
    "{%- set content = message['content'] -%}"
    "{%- if message.role == 'assistant' and loop.index0 < ns.last_user and '</think>' in content -%}"
    "{%- set content = content.split('</think>')[-1].lstrip('\\n') -%}"
    "{%- endif -%}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + content + '<|im_end|>' + '\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is true -%}{{- '<think>\\n' }}"
    "{%- elif enable_thinking is defined and enable_thinking is false -%}{{- '<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif -%}"
    "{%- endif -%}"
)


def fix_ouro_chat_template(directory):
    path = directory / "tokenizer_config.json"
    config = read_json(path)
    if "enable_thinking" in (config.get("chat_template") or ""):
        config["chat_template"] = OURO_THINKING_CHAT_TEMPLATE
        write_json(path, config)


def fix_token_configs(directory):
    model_type = read_json(directory / "config.json")["model_type"]
    if model_type == "huginn_raven":
        fix_raven_token_ids(directory)
    elif model_type == "ouro":
        fix_ouro_think_tokens(directory)
        fix_ouro_chat_template(directory)


def download_model(organization, name):
    directory = Path("models") / name
    snapshot_download(repo_id=f"{organization}/{name}", local_dir=directory)
    fix_token_configs(directory)
    print(f"Model downloaded to {directory}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--fix-only"]:
        for _, name in MODELS:
            if (Path("models") / name).exists():
                fix_token_configs(Path("models") / name)
    else:
        for organization, name in MODELS:
            download_model(organization, name)
