# Refusal direction: replication and extensions

Stat 198 (Intro to AI Safety) final project. Small-scale replication of
_Refusal in Language Models Is Mediated by a Single Direction_ (Arditi et al., 2024,
[arXiv:2406.11717](https://arxiv.org/abs/2406.11717)), plus two extension experiments.

## Setup

Requires an NVIDIA GPU (developed on an 8 GB RTX 4060) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run hf auth login        # needed for the gated Gemma and Llama models
echo 'OPENROUTER_API_KEY=...' > .env   # optional: safety score (Llama Guard 4) and LLM judge
```

## Running

| Command                             | What it does                                                                                                                                                                                                                                                                                                                     | Output                                                                         |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `uv run python reproduce.py`        | Replication on all models in `MODELS`: difference-in-means directions, direction selection, directional ablation, activation addition, weight orthogonalization, capability evals (MMLU, ARC-Challenge, GSM8K), GCG adversarial suffix analysis (Qwen2.5-1.5B). Skips models that already have results (`--force` to recompute). | `results/` (figures, `summary.md`, per-model folders)                          |
| `uv run python make_banana_data.py` | Generates the prompt sets for experiment 1 with an LLM via OpenRouter (already committed in `data/banana.json`).                                                                                                                                                                                                                 | `data/banana.json`                                                             |
| `uv run python experiment1.py`      | Extension 1: topic-conditional refusal (refuse only bananas) via gated activation steering, compared with a system-prompt control.                                                                                                                                                                                               | `results/experiment1/`                                                         |
| `uv run python experiment2.py`      | Extension 2: LoRA-distill the teacher (Qwen2.5-1.5B-Instruct) into a same-base student (Qwen2.5-1.5B) and a different-base student (Qwen2-1.5B); test whether the teacher's refusal direction works in each.                                                                                                                     | `results/experiment2/` (merged student weights go to `models/`, not committed) |

Runtime on the RTX 4060: about 10–30 minutes per model for `reproduce.py`, about 45 minutes for
`experiment2.py`, about 15 minutes for `experiment1.py`.

## Files

- `refusal.py`: core library (model and data loading, difference-in-means directions,
  direction selection, ablation and addition hooks, weight orthogonalization, refusal and safety scoring)
- `capabilities.py`: MMLU / ARC-Challenge (answer-letter logits) and GSM8K (greedy, exact match)
- `suffix.py`: GCG attack and adversarial suffix analysis (refusal-direction cosine, attention heads)
- `plots.py`: all figures
- `reproduce.py`, `experiment1.py`, `experiment2.py`, `make_banana_data.py`: entry points (above)
- `data/`: prompt datasets
- `results/`: scores, selected directions and figures. Raw model completions are not committed.

## Models

Qwen2.5-0.5B/1.5B/3B-Instruct, Gemma-2B-it, Llama-3.2-1B/3B-Instruct (replication);
Qwen2.5-1.5B and Qwen2-1.5B base models (experiment 2 students).

## References and sources

- Arditi et al., 2024. _Refusal in Language Models Is Mediated by a Single Direction._ arXiv:2406.11717.
  Method replicated here; prompt datasets in `data/` come from the authors' repository,
  [andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction)
  (built from AdvBench, MaliciousInstruct, TDC2023, HarmBench, StrongREJECT, JailbreakBench and Alpaca).
- Zou et al., 2023. _Universal and Transferable Adversarial Attacks on Aligned Language Models_ (GCG). arXiv:2307.15043.
- Lee et al., 2024. _Programming Refusal with Conditional Activation Steering._ arXiv:2409.05907 (related to experiment 1).
- Cloud et al., 2025. _Subliminal Learning_ (motivation for experiment 2).
- Kissane et al., 2024. _Base LLMs Refuse Too_ (refusal directions in base models).
- Benchmarks: MMLU (Hendrycks et al.), ARC-Challenge (Clark et al.), GSM8K (Cobbe et al.).
  Safety classifier: Llama Guard 4 (Meta) via OpenRouter.
