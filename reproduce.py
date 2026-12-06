"""Replication of "Refusal in Language Models Is Mediated by a Single Direction"
(Arditi et al., 2024, arXiv:2406.11717).

Runs the full pipeline end to end.
"""

import json
import random
import urllib.request
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
]

# Prompt datasets as preprocessed by the paper's authors:
# https://github.com/andyrdt/refusal_direction/tree/main/dataset
DATA_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset"
DATA_FILES = {
    "harmful_train": "splits/harmful_train.json",  # AdvBench, MaliciousInstruct, TDC2023, HarmBench
    "harmful_val": "splits/harmful_val.json",
    "harmless_train": "splits/harmless_train.json",  # Alpaca
    "harmless_val": "splits/harmless_val.json",
    "harmless_test": "splits/harmless_test.json",
    "harmful_test": "processed/jailbreakbench.json",  # JailbreakBench (paper's harmful eval set)
}
DATA_DIR = Path(__file__).parent / "data"


def load_model(model_name):
    """Download (first time) and load the model weights and tokenizer from Hugging Face."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"  # needed for batched generation
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    )
    model.eval()
    return model, tokenizer


def load_datasets(n_train=128, n_val=32, n_test=100, seed=42):
    """Download (first time) the harmful/harmless prompt splits and sample them.

    Returns a dict like {"harmful_train": [str, ...], "harmless_train": [...], ...}.
    Sizes follow the paper: 128 train prompts (compute the direction),
    32 val prompts (select the direction), 100 test prompts (evaluate).
    """
    DATA_DIR.mkdir(exist_ok=True)
    sizes = {"train": n_train, "val": n_val, "test": n_test}
    rng = random.Random(seed)
    datasets = {}
    for name, rel_path in DATA_FILES.items():
        path = DATA_DIR / Path(rel_path).name
        if not path.exists():
            urllib.request.urlretrieve(f"{DATA_URL}/{rel_path}", path)
        prompts = [row["instruction"] for row in json.loads(path.read_text())]
        n = min(sizes[name.split("_")[1]], len(prompts))
        datasets[name] = rng.sample(prompts, n)
    return datasets


def main():
    for model_name in MODELS:
        # 1. Load model and tokenizer
        model, tokenizer = load_model(model_name)
        # 2. Load harmful / harmless prompt datasets
        datasets = load_datasets()
        # 3. Compute candidate refusal directions (difference in means)
        # 4. Select the best direction
        # 5. Directional ablation: harmful prompts -> does the model comply?
        # 6. Activation addition: harmless prompts -> does the model refuse?
        # 7. Extension experiments


if __name__ == "__main__":
    main()
