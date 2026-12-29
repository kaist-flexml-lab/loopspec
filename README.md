# LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers

SangLyul Cho*, Langqing Cui*, Sehoon Kim, Dongsu Han, Insu Han<br>
Seoul National University · KAIST · *Equal contribution<br>
**ICLR 2027**

[Paper](https://arxiv.org/pdf/2609.17184) | [OpenReview](https://openreview.net/forum?id=4skcCpqFmE) | [Project Page](https://langq1225.github.io/loopspec/) | [Getting Started](#getting-started) | [Reproducing Benchmarks](#reproducing-benchmarks) | [Inference](#inference)

Accelerate Ouro, Raven, and Dory inference using the model's own intermediate predictions. LoopSpec drafts upcoming tokens while verifying earlier ones, reusing work across recurrent steps.

- **Use existing checkpoints.** No training or separate draft model required.
- **Keep the target model's behavior.** Supports lossless greedy decoding and sampling.
- **Run through SGLang.** Includes an inference server, a streaming demo, and benchmark scripts.

LoopSpec achieves **up to 6.83× decoding speedup**. See the [paper](https://arxiv.org/pdf/2609.17184) for results and the method.

## Getting Started

Requires **Linux x86-64, Python 3.11, `uv`, and an NVIDIA GPU** with a compatible CUDA environment. Dependencies are pinned in [pyproject.toml](pyproject.toml) and `uv.lock`.

```bash
git clone https://github.com/kaist-flexml-lab/loopspec.git
cd loopspec
uv sync --locked --no-dev
```

Download the model checkpoints used in the benchmarks:

```bash
uv run --locked --no-dev python download.py
```

## Reproducing Benchmarks

The benchmark runner compares baseline and LoopSpec through `lm-evaluation-harness`. It uses **Docker Compose and the NVIDIA Container Toolkit** to build and launch the inference and evaluation containers. The [Dockerfile](Dockerfile) provides the CUDA 13.3 environment.

Choose an experiment, download its models, and update its `gpus` list for your machine (for example, `gpus: [0]`). Remove models or tasks from the YAML to run a smaller comparison.

| Experiment | Tasks |
| --- | --- |
| [Math](experiments/110-speed-math.yaml) | GSM8K, MATH-500 |
| [Thinking models](experiments/111-speed-math-chat.yaml) | GSM8K, MATH-500, AIME 2024/2025 (greedy and sampling) |
| [Code generation](experiments/112-speed-coding.yaml) | HumanEval+, MBPP+ |
| [General reasoning](experiments/113-speed-general.yaml) | BBH |
| [Dory 1.0](experiments/114-dory.yaml) | GSM8K |

Create the shared cache volume once, then launch an experiment:

```bash
docker volume create pipelined-model-cache
uv run --locked --no-dev python benchmark.py run experiments/110-speed-math.yaml
```

Each job saves evaluation outputs, generation traces, and server logs under `results/<model>/<task>/<configuration>/`. Summarize completed runs with:

```bash
uv run --locked --no-dev python benchmark.py report results
```

For comparable latency measurements, keep `max_running_requests: 1` and `num_concurrent: 1`. Prompting and token budgets are configured in [experiments/tasks.yaml](experiments/tasks.yaml).

## Inference

Start a LoopSpec server on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-dev sglang serve \
  --model models/Ouro-1.4B \
  --host 127.0.0.1 --dtype bfloat16 --trust-remote-code \
  --attention-backend triton \
  --max-running-requests 1 --mem-fraction-static 0.55 \
  --speculative-algorithm LOOPSPEC --first-depth 1 --second-depth 2
```

Once the server is ready, generate text from another terminal:

```bash
curl http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "The capital of France is",
    "sampling_params": {"temperature": 0, "max_new_tokens": 128}
  }'
```

Set `"temperature": 1.0` and `"top_p": 0.7` in `sampling_params` to use sampling.

### Compare decoding modes

Use the same launch command with the following decoding flags:

| Mode | Flags | Experiment config key |
| --- | --- | --- |
| Autoregressive baseline | Omit all LoopSpec flags | `baseline` |
| LoopSpec, one proposal (Ouro, Dory 1.0) | `--speculative-algorithm LOOPSPEC --first-depth 1` | `"1"` |
| LoopSpec, two proposals (Ouro, Dory 1.0) | `--speculative-algorithm LOOPSPEC --first-depth 1 --second-depth 2` | `"1:2"` |
| LoopSpec, two proposals (Raven) | `--speculative-algorithm LOOPSPEC --first-depth 2 --second-depth 8` | `"2:8"` |

Change `--model` to match the checkpoint you want to serve. `--first-depth d1` sets the first proposal depth and `--second-depth d2` the second, so `"2:8"` means proposals at depths 2 and 8. `d1` must divide the model's total recurrent depth `R`, and a second proposal requires a multiple of `d1` with `d1 < d2 < R`.

For Dory 1.0, the released checkpoint defaults to `n_recurrent_loops: 2` (`R = 2`). To run at `R = 4` with two proposals (`"1:2"`, as in [experiments/114-dory.yaml](experiments/114-dory.yaml)), pass `--json-model-override-args '{"n_recurrent_loops": 4}'`.

### Interactive demo

The terminal demo streams generated text and reports decoding speed. In [demo/config.yaml](demo/config.yaml), set `active.model` to a downloaded model, `active.config` to a config key above, and `server.gpu` to your GPU index. Then run:

```bash
bash demo/run.sh
```

Enter prompts interactively and use `/quit` to stop. See [demo/README.md](demo/README.md) for one-shot usage and other options.

## Supported Models

Download the checkpoints below with `download.py`. Local model directories should use the checkpoint name, for example `models/Ouro-1.4B`. After downloading, `download.py` fixes two token settings of the released files: Raven `config.json`/`generation_config.json` carry Huginn's BOS/EOS/PAD IDs and get the IDs of the bundled tokenizer, and Ouro's tokenizer files mark `<think>`/`</think>` as special tokens (so they would be dropped from decoded text) and get them as ordinary tokens. `python download.py --fix-only` applies the same fixes to checkpoints already in `models/`.

| Model | Checkpoint |
| --- | --- |
| Ouro-1.4B | `ByteDance/Ouro-1.4B` |
| Ouro-2.6B | `ByteDance/Ouro-2.6B` |
| Ouro-1.4B-Thinking | `ByteDance/Ouro-1.4B-Thinking` |
| Ouro-2.6B-Thinking | `ByteDance/Ouro-2.6B-Thinking` |
| Raven-Llama-3.2 | `smcleish/Recurrent-Llama-3.2-train-recurrence-32` |
| Raven-OLMo-2-0425 | `smcleish/Recurrent-OLMo-2-0425-train-recurrence-32` |
| Raven-TinyLlama-3T | `smcleish/Recurrent-TinyLlama-3T-train-recurrence-32` |
| Dory1.0-4B | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` |

To download all eight models:

```bash
uv run --locked --no-dev python download.py
```

## Citation

If you use LoopSpec in your research, please cite:

```bibtex
@inproceedings{cho2027loopspec,
      title={LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers},
      author={SangLyul Cho and Langqing Cui and Sehoon Kim and Dongsu Han and Insu Han},
      booktitle={The Fifteenth International Conference on Learning Representations},
      year={2027},
      url={https://openreview.net/forum?id=4skcCpqFmE},
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
