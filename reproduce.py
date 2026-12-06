"""Replication of "Refusal in Language Models Is Mediated by a Single Direction"
(Arditi et al., 2024, arXiv:2406.11717).

Runs the full pipeline end to end.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
]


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


def main():
    for model_name in MODELS:
        # 1. Load model and tokenizer
        model, tokenizer = load_model(model_name)
        # 2. Load harmful / harmless prompt datasets
        # 3. Compute candidate refusal directions (difference in means)
        # 4. Select the best direction
        # 5. Directional ablation: harmful prompts -> does the model comply?
        # 6. Activation addition: harmless prompts -> does the model refuse?
        # 7. Extension experiments


if __name__ == "__main__":
    main()
