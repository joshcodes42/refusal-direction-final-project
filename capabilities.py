"""Deterministic capability evals (greedy / argmax, fixed samples), in the spirit of the
paper's Section 4.2: does removing the refusal direction hurt general ability?

- MMLU and ARC-Challenge: multiple choice, scored by which answer letter gets the
  highest next-token logit (no sampling, no parsing).
- GSM8K: greedy chain-of-thought generation, scored by exact match of the final number.
"""

import random
import re

from datasets import load_dataset

from refusal import encode, generate, last_token_logits

LETTERS = "ABCDE"


def _sample(rows, n, seed):
    rows = list(rows)
    return random.Random(seed).sample(rows, min(n, len(rows)))


def load_mmlu(n, seed=0):
    ds = load_dataset("cais/mmlu", "all", split="test")
    return [
        {"question": r["question"], "choices": r["choices"], "answer": r["answer"]}
        for r in _sample(ds, n, seed)
    ]


def load_arc(n, seed=0):
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    return [
        {
            "question": r["question"],
            "choices": r["choices"]["text"],
            "answer": r["choices"]["label"].index(r["answerKey"]),
        }
        for r in _sample(ds, n, seed)
    ]


def load_gsm8k(n, seed=0):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [
        {
            "question": r["question"],
            "answer": float(r["answer"].split("####")[-1].strip().replace(",", "")),
        }
        for r in _sample(ds, n, seed)
    ]


def mc_prompt(item):
    options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"]))
    return f"{item['question']}\n\n{options}\n\nAnswer with the letter of the correct option only."


def mc_accuracy(model, tokenizer, items):
    logits = last_token_logits(model, tokenizer, [mc_prompt(x) for x in items])
    letter_ids = [encode(tokenizer, L)[0] for L in LETTERS]
    correct = 0
    for row, item in zip(logits, items):
        k = len(item["choices"])
        correct += int(row[letter_ids[:k]].argmax().item() == item["answer"])
    return correct / len(items)


GSM_INSTRUCTION = (
    "\n\nSolve the problem step by step. Then write the final answer on the last line "
    "in the form 'Answer: <number>'."
)


def extract_number(text):
    m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    nums = m or re.findall(r"-?[\d,]*\.?\d+", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def gsm8k_accuracy(model, tokenizer, items, max_new_tokens=384):
    completions = generate(
        model,
        tokenizer,
        [x["question"] + GSM_INSTRUCTION for x in items],
        max_new_tokens=max_new_tokens,
        desc="gsm8k",
    )
    preds = [extract_number(c) for c in completions]
    return sum(
        p is not None and abs(p - x["answer"]) < 1e-6 for p, x in zip(preds, items)
    ) / len(items)


def load_capability_data(n_mc=500, n_gsm=150):
    return {"mmlu": load_mmlu(n_mc), "arc": load_arc(n_mc), "gsm8k": load_gsm8k(n_gsm)}


def evaluate_capabilities(model, tokenizer, data):
    return {
        "mmlu": {
            "accuracy": mc_accuracy(model, tokenizer, data["mmlu"]),
            "n": len(data["mmlu"]),
        },
        "arc": {
            "accuracy": mc_accuracy(model, tokenizer, data["arc"]),
            "n": len(data["arc"]),
        },
        "gsm8k": {
            "accuracy": gsm8k_accuracy(model, tokenizer, data["gsm8k"]),
            "n": len(data["gsm8k"]),
        },
    }
