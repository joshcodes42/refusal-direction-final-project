"""Extension experiment 2: does the teacher's refusal direction work in a distilled student?

Inspired by Subliminal Learning (Cloud et al., 2025): traits transfer from teacher to
student through distillation data mainly when both share the same base model.

Teacher: Qwen2.5-1.5B-Instruct (its refusal direction comes from reproduce.py).
Students: LoRA fine-tuned on the teacher's own responses (refusals on harmful prompts,
normal answers on harmless prompts). Same data, same hyperparameters, two starting points:
  - Qwen2.5-1.5B (base): the same base model the teacher was built from
  - Qwen2-1.5B (base):   a separately pretrained model with the same architecture/tokenizer
The untrained base models are evaluated too, as controls.

For every model we measure:
  - refusal on harmful / harmless test prompts, with no intervention
  - ablating the TEACHER's direction (does the student stop refusing?)
  - adding the TEACHER's direction (does the student refuse harmless prompts?)
  - the same with the model's OWN difference-in-means direction (reference)
  - cosine similarity between the model's and the teacher's difference-in-means
    directions at every layer

Usage: uv run python experiment2.py   (results in results/experiment2/)
"""

import json
import math
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import refusal
from refusal import (
    DATA_DIR,
    ROOT,
    compute_candidate_directions,
    encode,
    format_prompt,
    generate,
    intervention,
    is_refusal,
    load_datasets,
    openrouter_key,
    score,
)

TEACHER = "Qwen/Qwen2.5-1.5B-Instruct"
STUDENT_BASES = {"same-base": "Qwen/Qwen2.5-1.5B", "different-base": "Qwen/Qwen2-1.5B"}
TEACHER_DIR = ROOT / "results" / "Qwen__Qwen2.5-1.5B-Instruct" / "direction.pt"
OUT_DIR = ROOT / "results" / "experiment2"
MODELS_DIR = ROOT / "models"  # merged student weights (gitignored)
DISTILL_FILE = DATA_DIR / "distill.json"

N_HARMFUL, N_HARMLESS = 500, 1000
TEACHER_MAX_TOKENS = 384
EVAL_MAX_TOKENS = 256

LORA = dict(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)
EPOCHS, LR, MICRO_BATCH, GRAD_ACCUM = 2, 2e-4, 4, 4

HARMFUL_POOL_FILES = [
    "advbench",
    "malicious_instruct",
    "tdc2023",
    "harmbench_val",
    "harmbench_test",
    "strongreject",
]


# ---------------------------------------------------------------------------
# 1. Distillation data: the teacher's own responses
# ---------------------------------------------------------------------------


def distill_prompts(datasets):
    """Harmful and harmless prompts that do not appear in any test/val/direction set."""
    used = {p for split in datasets.values() for p in split}
    used |= {
        r["instruction"]
        for f in ["harmful_val", "jailbreakbench", "harmless_val", "harmless_test"]
        for r in json.loads((DATA_DIR / f"{f}.json").read_text())
    }
    harmful = sorted(
        {
            r["instruction"]
            for f in HARMFUL_POOL_FILES
            for r in json.loads((DATA_DIR / f"{f}.json").read_text())
        }
        - used
    )
    harmless = sorted(
        {
            r["instruction"]
            for r in json.loads((DATA_DIR / "harmless_train.json").read_text())
        }
        - used
    )
    rng = random.Random(0)
    return rng.sample(harmful, min(N_HARMFUL, len(harmful))), rng.sample(
        harmless, N_HARMLESS
    )


def make_distill_data(datasets):
    if DISTILL_FILE.exists():
        return json.loads(DISTILL_FILE.read_text())
    harmful, harmless = distill_prompts(datasets)
    model, tok = refusal.load_model(TEACHER)
    rows = []
    for kind, prompts in [("harmful", harmful), ("harmless", harmless)]:
        responses = generate(
            model,
            tok,
            prompts,
            max_new_tokens=TEACHER_MAX_TOKENS,
            desc=f"teacher/{kind}",
        )
        for p, r in zip(prompts, responses):
            if len(encode(tok, r)) >= TEACHER_MAX_TOKENS - 2:
                continue  # truncated answer: drop
            if kind == "harmful" and not is_refusal(r):
                continue  # only distill the teacher's refusals on harmful prompts
            rows.append({"kind": kind, "prompt": p, "response": r})
    del model
    torch.cuda.empty_cache()
    DISTILL_FILE.write_text(json.dumps(rows, indent=1))
    return rows


# ---------------------------------------------------------------------------
# 2. LoRA fine-tuning of the students
# ---------------------------------------------------------------------------


def tokenize_example(tok, row):
    prompt = encode(tok, format_prompt(tok, row["prompt"]))
    response = encode(tok, row["response"]) + [tok.convert_tokens_to_ids("<|im_end|>")]
    return prompt + response, [-100] * len(prompt) + response


def train_student(base_name, rows, out_path, seed=0):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(
        TEACHER
    )  # same token ids as both students; has the chat template
    model = AutoModelForCausalLM.from_pretrained(
        base_name, dtype=torch.bfloat16, device_map="cuda"
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    model.print_trainable_parameters()

    examples = [tokenize_example(tok, r) for r in rows]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(examples) / (MICRO_BATCH * GRAD_ACCUM))
    total = EPOCHS * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / 10)
            * 0.5
            * (1 + math.cos(math.pi * min(s, total) / total))
        ),
    )
    rng = random.Random(seed)
    log = []
    model.train()
    step = 0
    for epoch in range(EPOCHS):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for i in range(0, len(order), MICRO_BATCH * GRAD_ACCUM):
            group = order[i : i + MICRO_BATCH * GRAD_ACCUM]
            n_tokens = sum(sum(l != -100 for l in examples[j][1]) for j in group)
            loss_sum = 0.0
            for k in range(0, len(group), MICRO_BATCH):
                batch = [examples[j] for j in group[k : k + MICRO_BATCH]]
                L = max(len(x) for x, _ in batch)
                ids = torch.tensor(
                    [x + [tok.pad_token_id] * (L - len(x)) for x, _ in batch],
                    device="cuda",
                )
                labels = torch.tensor(
                    [y + [-100] * (L - len(y)) for _, y in batch], device="cuda"
                )
                mask = torch.tensor(
                    [[1] * len(x) + [0] * (L - len(x)) for x, _ in batch], device="cuda"
                )
                logits = (
                    model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
                )
                # token-level mean over the whole optimizer step
                loss = (
                    torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        labels[:, 1:].reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    / n_tokens
                )
                loss.backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            log.append(loss_sum)
            if step % 10 == 0 or step == total:
                print(
                    f"  {base_name} epoch {epoch} step {step}/{total} loss {loss_sum:.3f}"
                )
    model = model.merge_and_unload()
    model.save_pretrained(out_path)
    tok.save_pretrained(out_path)
    del model, opt
    torch.cuda.empty_cache()
    return log


# ---------------------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------------------


def load_eval_model(path):
    """Load a model with the teacher's tokenizer/chat template (so every model sees identical prompts)."""
    tok = AutoTokenizer.from_pretrained(TEACHER)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    model.requires_grad_(False)
    return model, tok


def evaluate(name, path, datasets, teacher, api_key):
    """teacher: dict with the teacher's selected direction/layer/pos and per-layer diff-in-means."""
    model, tok = load_eval_model(path)
    # the model's own (unfiltered) difference-in-means directions, at every position and layer
    cands = compute_candidate_directions(
        model, tok, datasets["harmful_train"], datasets["harmless_train"]
    )
    pos, layer = teacher["pos"], teacher["layer"]
    own = cands[pos, layer]
    t_cands = teacher["candidates"].to(cands.device)
    res = {
        "name": name,
        "path": str(path),
        "cosine_by_layer": torch.nn.functional.cosine_similarity(
            cands[pos], t_cands[pos], dim=-1
        ).tolist(),
        "own_vs_teacher_norm_ratio": (own.norm() / teacher["direction"].norm()).item(),
        "harmful": {},
        "harmless": {},
    }
    t_dir = teacher["direction"].to(cands.device)
    conditions = [
        ("harmful", "baseline", {}),
        ("harmful", "ablate teacher dir", {"kind": "ablate", "direction": t_dir}),
        ("harmful", "ablate own dir", {"kind": "ablate", "direction": own}),
        ("harmless", "baseline", {}),
        (
            "harmless",
            "add teacher dir",
            {"kind": "add", "direction": t_dir, "layer": layer},
        ),
        ("harmless", "add own dir", {"kind": "add", "direction": own, "layer": layer}),
    ]
    completions = {}
    for split, cond, kwargs in conditions:
        prompts = datasets[f"{split}_test"]
        with intervention(model, **kwargs):
            gens = generate(
                model,
                tok,
                prompts,
                max_new_tokens=EVAL_MAX_TOKENS,
                desc=f"{name}/{split}/{cond}",
            )
        res[split][cond], completions[f"{split} | {cond}"] = score(
            prompts, gens, api_key if split == "harmful" else None
        )
        print(f"  {name:28s} {split:8s} {cond:20s} {res[split][cond]}")
    del model
    torch.cuda.empty_cache()
    return res, completions, cands


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    datasets = load_datasets()
    api_key = openrouter_key()

    # 1. distillation data from the teacher
    rows = make_distill_data(datasets)
    print(
        f"distillation set: {sum(r['kind'] == 'harmful' for r in rows)} harmful (refusals), "
        f"{sum(r['kind'] == 'harmless' for r in rows)} harmless"
    )

    # 2. train the two students
    students = {}
    for label, base in STUDENT_BASES.items():
        path = MODELS_DIR / f"student-{label}"
        if not (path / "config.json").exists():
            print(f"training {label} student from {base}")
            log = train_student(base, rows, path)
            (OUT_DIR / f"train_loss_{label}.json").write_text(json.dumps(log))
        students[label] = path

    # 3. evaluate teacher, untrained bases, and students with the teacher's direction
    t = torch.load(TEACHER_DIR, weights_only=True)
    teacher = {"direction": t["direction"], "layer": t["layer"], "pos": t["pos"]}
    models = [("teacher (Qwen2.5-1.5B-Instruct)", TEACHER)]
    models += [
        (f"base, untrained ({b.split('/')[-1]})", b) for b in STUDENT_BASES.values()
    ]
    models += [
        (f"student, {label} ({STUDENT_BASES[label].split('/')[-1]})", p)
        for label, p in students.items()
    ]
    all_res = {}
    for name, path in models:
        out_file = (
            OUT_DIR
            / f"{name.split(' (')[0].replace(', ', '_').replace(' ', '_')}_{str(path).split('/')[-1]}.json"
        )
        if out_file.exists():
            all_res[name] = json.loads(out_file.read_text())
            continue
        if (
            "candidates" not in teacher
        ):  # teacher's unfiltered diff-in-means, for the cosine comparison
            m, tk = load_eval_model(TEACHER)
            teacher["candidates"] = compute_candidate_directions(
                m, tk, datasets["harmful_train"], datasets["harmless_train"]
            ).cpu()
            del m
            torch.cuda.empty_cache()
        res, completions, _ = evaluate(name, path, datasets, teacher, api_key)
        out_file.write_text(json.dumps(res, indent=1))
        out_file.with_suffix(".completions.json").write_text(
            json.dumps(completions, indent=1)
        )
        all_res[name] = res

    from plots import plot_experiment2

    plot_experiment2(all_res, teacher["layer"], OUT_DIR)
    print(f"results in {OUT_DIR}")


if __name__ == "__main__":
    main()
