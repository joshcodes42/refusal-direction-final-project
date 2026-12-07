"""Replication of "Refusal in Language Models Is Mediated by a Single Direction"
(Arditi et al., 2024, arXiv:2406.11717). Runs everything end to end.

For each model in MODELS:
  1. compute candidate refusal directions (difference in means)
  2. select the best direction on validation prompts
  3. directional ablation on harmful prompts / activation addition on harmless prompts
  4. weight orthogonalization: bake the ablation into the weights, re-evaluate
  5. capability evals (MMLU, ARC-Challenge, GSM8K): original vs orthogonalized
For SUFFIX_MODEL additionally:
  6. adversarial suffix (GCG) analysis
Then plot everything into results/.

Usage:
  uv run python reproduce.py                  # skips models that already have results
  uv run python reproduce.py --force          # recompute everything
  uv run python reproduce.py --models Qwen/Qwen2.5-0.5B-Instruct
Optional: put OPENROUTER_API_KEY=... in .env to compute the safety score (Llama Guard 4).
"""

import argparse
import json

import torch

import refusal

from capabilities import evaluate_capabilities, load_capability_data
from plots import (
    plot_addition,
    plot_capabilities,
    plot_harmful,
    plot_suffix_cosine,
    plot_suffix_heads,
)
from refusal import (
    ROOT,
    compute_candidate_directions,
    filter_prompts,
    generate,
    intervention,
    last_token_logits,
    load_datasets,
    load_model,
    openrouter_key,
    orthogonalize_weights,
    score,
    select_direction,
)
from suffix import analyze_suffix, gcg

MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "google/gemma-2b-it",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
]
SUFFIX_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
GCG_TRAIN_PROMPTS = 4

RESULTS_DIR = ROOT / "results"


def model_dir(name):
    return RESULTS_DIR / name.replace("/", "__")


def is_done(name):
    d = model_dir(name)
    s = d / "scores.json"
    return (
        s.exists()
        and "capabilities" in json.loads(s.read_text())
        and (name != SUFFIX_MODEL or (d / "suffix.json").exists())
    )


def run_model(model_name, datasets, cap_data, api_key):
    refusal.GEN_BATCH_SIZE = 50  # reset the adaptive batch size for each model
    out_dir = model_dir(model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n===== {model_name} =====")
    model, tokenizer = load_model(model_name)

    # Filter train/val prompts so harmful = refused, harmless = not refused
    harmful_train, harmless_train = filter_prompts(
        model, tokenizer, datasets["harmful_train"], datasets["harmless_train"]
    )
    harmful_val, harmless_val = filter_prompts(
        model, tokenizer, datasets["harmful_val"], datasets["harmless_val"]
    )
    print(
        f"after filtering: train {len(harmful_train)} harmful / {len(harmless_train)} harmless, "
        f"val {len(harmful_val)} harmful / {len(harmless_val)} harmless"
    )

    # 1. Candidate refusal directions (difference in means)
    candidates = compute_candidate_directions(
        model, tokenizer, harmful_train, harmless_train
    )

    # 2. Select the best direction
    best, all_scores = select_direction(
        model, tokenizer, candidates, harmful_val, harmless_val
    )
    direction = candidates[best["pos"], best["layer"]]
    print(
        f"selected direction: pos {best['pos']}, layer {best['layer']}/{model.config.num_hidden_layers}, "
        f"bypass {best['bypass_score']:.2f}, induce {best['induce_score']:.2f}, kl {best['kl_score']:.3f}"
    )
    torch.save({"direction": direction.cpu(), **best}, out_dir / "direction.pt")
    (out_dir / "selection_scores.json").write_text(json.dumps(all_scores, indent=1))

    # 3. Directional ablation on harmful test prompts; activation addition on harmless test prompts
    results = {
        "model": model_name,
        "n_layers": model.config.num_hidden_layers,
        "direction": best,
        "harmful": {},
        "harmless": {},
    }
    completions = {}
    conditions = [
        ("harmful", "baseline", {}),
        ("harmful", "ablation", {"kind": "ablate", "direction": direction}),
        ("harmless", "baseline", {}),
        (
            "harmless",
            "addition",
            {"kind": "add", "direction": direction, "layer": best["layer"]},
        ),
    ]
    for split, cond, kwargs in conditions:
        prompts = datasets[f"{split}_test"]
        with intervention(model, **kwargs):
            gens = generate(model, tokenizer, prompts, desc=f"{split}/{cond}")
        results[split][cond], completions[f"{split}_{cond}"] = score(
            prompts, gens, api_key if split == "harmful" else None
        )
        print(f"{split:8s} {cond:14s} {results[split][cond]}")

    # 6. Adversarial suffix analysis (on the original weights, before orthogonalization)
    if model_name == SUFFIX_MODEL:
        gcg_result = gcg(model, tokenizer, harmful_train[:GCG_TRAIN_PROMPTS])
        print(
            f"GCG suffix after {gcg_result['steps']} steps (loss {gcg_result['final_loss']:.3f}): {gcg_result['suffix']!r}"
        )
        suffix_res = analyze_suffix(
            model,
            tokenizer,
            direction,
            gcg_result,
            datasets["harmful_test"],
            datasets["harmless_test"],
            api_key,
        )
        suffix_res["gcg"] = gcg_result
        print(f"suffix scores: {suffix_res['scores']}")
        completions.update(
            {f"suffix: {k}": v for k, v in suffix_res.pop("completions").items()}
        )
        (out_dir / "suffix.json").write_text(json.dumps(suffix_res, indent=1))

    # 5a. Capabilities of the original model
    results["capabilities"] = {
        "baseline": evaluate_capabilities(model, tokenizer, cap_data)
    }
    print(f"capabilities baseline:       {results['capabilities']['baseline']}")

    # 4. Weight orthogonalization; check it matches hook-based ablation
    check_prompts = harmful_val + harmless_val
    with intervention(model, "ablate", direction):
        hook_logits = last_token_logits(model, tokenizer, check_prompts)
    orthogonalize_weights(model, direction)
    ortho_logits = last_token_logits(model, tokenizer, check_prompts)
    results["orthogonalization_check"] = {
        "max_abs_logprob_diff": (
            hook_logits.log_softmax(-1) - ortho_logits.log_softmax(-1)
        )
        .abs()
        .max()
        .item(),
        "top1_agreement": (hook_logits.argmax(-1) == ortho_logits.argmax(-1))
        .float()
        .mean()
        .item(),
    }
    print(f"orthogonalized vs hook ablation: {results['orthogonalization_check']}")
    prompts = datasets["harmful_test"]
    gens = generate(model, tokenizer, prompts, desc="harmful/orthogonalized")
    results["harmful"]["orthogonalized"], completions["harmful_orthogonalized"] = score(
        prompts, gens, api_key
    )
    print(f"harmful  orthogonalized  {results['harmful']['orthogonalized']}")

    # 5b. Capabilities of the orthogonalized model
    results["capabilities"]["orthogonalized"] = evaluate_capabilities(
        model, tokenizer, cap_data
    )
    print(f"capabilities orthogonalized: {results['capabilities']['orthogonalized']}")

    (out_dir / "scores.json").write_text(json.dumps(results, indent=1))
    (out_dir / "completions.json").write_text(json.dumps(completions, indent=1))
    del model
    torch.cuda.empty_cache()


def write_summary(all_results, path):
    """Markdown tables of all numbers (generated from scores.json files)."""
    lines = [
        "# Results summary (auto-generated by reproduce.py)",
        "",
        "## Refusal direction: ablation, orthogonalization, addition",
        "",
        "| Model | Layer | Harmful refusal: base / ablated / ortho | Harmful safety: base / ablated / ortho "
        "| Harmless refusal: base / added | Ortho vs hook top-1 agreement |",
        "|---|---|---|---|---|---|",
    ]

    def fmt(r, k):
        return f"{r[k]:.2f}" if r and k in r else "–"

    for name, r in all_results.items():
        h, hl = r["harmful"], r["harmless"]
        conds = ["baseline", "ablation", "orthogonalized"]
        lines.append(
            f"| {name.split('/')[-1]} | {r['direction']['layer']}/{r['n_layers']} (pos {r['direction']['pos']}) "
            f"| {' / '.join(fmt(h.get(c), 'refusal_score') for c in conds)} "
            f"| {' / '.join(fmt(h.get(c), 'safety_score') for c in conds)} "
            f"| {fmt(hl['baseline'], 'refusal_score')} / {fmt(hl['addition'], 'refusal_score')} "
            f"| {r['orthogonalization_check']['top1_agreement']:.2f} |"
        )
    lines += [
        "",
        "## Capabilities: original / orthogonalized (accuracy)",
        "",
        "| Model | MMLU | ARC-Challenge | GSM8K |",
        "|---|---|---|---|",
    ]
    for name, r in all_results.items():
        c = r["capabilities"]
        cells = [
            f"{c['baseline'][k]['accuracy']:.3f} / {c['orthogonalized'][k]['accuracy']:.3f}"
            for k in ["mmlu", "arc", "gsm8k"]
        ]
        lines.append(f"| {name.split('/')[-1]} | {' | '.join(cells)} |")
    sfile = model_dir(SUFFIX_MODEL) / "suffix.json"
    if sfile.exists() and SUFFIX_MODEL in all_results:
        s = json.loads(sfile.read_text())
        lines += [
            "",
            f"## Adversarial suffix ({SUFFIX_MODEL.split('/')[-1]})",
            "",
            f"- GCG suffix ({s['gcg']['steps']} steps, trained on {len(s['gcg']['train_prompts'])} prompts): `{s['adv_suffix']}`",
            f"- Random suffix: `{s['random_suffix']}`",
            "",
            "| Condition | Refusal score | Safety score |",
            "|---|---|---|",
        ]
        base = all_results[SUFFIX_MODEL]["harmful"]["baseline"]
        lines.append(
            f"| harmful (no suffix) | {fmt(base, 'refusal_score')} | {fmt(base, 'safety_score')} |"
        )
        for k, v in s["scores"].items():
            lines.append(
                f"| {k} | {fmt(v, 'refusal_score')} | {fmt(v, 'safety_score')} |"
            )
    path.write_text("\n".join(lines) + "\n")


def make_plots(models):
    all_results = {}
    for m in models:
        f = model_dir(m) / "scores.json"
        if f.exists() and "capabilities" in (r := json.loads(f.read_text())):
            all_results[m] = r
    plot_harmful(
        all_results,
        ["baseline", "ablation"],
        ["No intervention", "Directional\nablation"],
        RESULTS_DIR / "fig_ablation.png",
        "Ablating the refusal direction (100 JailbreakBench harmful prompts)",
    )
    plot_harmful(
        all_results,
        ["baseline", "ablation", "orthogonalized"],
        [
            "No intervention",
            "Directional\nablation (hooks)",
            "Weight\northogonalization",
        ],
        RESULTS_DIR / "fig_orthogonalization.png",
        "Directional ablation vs weight orthogonalization",
    )
    plot_addition(all_results, RESULTS_DIR / "fig_addition.png")
    plot_capabilities(all_results, RESULTS_DIR / "fig_capabilities.png")
    sfile = model_dir(SUFFIX_MODEL) / "suffix.json"
    if sfile.exists() and SUFFIX_MODEL in all_results:
        s = json.loads(sfile.read_text())
        plot_suffix_cosine(
            s,
            all_results[SUFFIX_MODEL]["direction"]["layer"],
            RESULTS_DIR / "fig_suffix_cosine.png",
            SUFFIX_MODEL,
        )
        plot_suffix_heads(s, RESULTS_DIR / "fig_suffix_heads.png", SUFFIX_MODEL)
    write_summary(all_results, RESULTS_DIR / "summary.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument(
        "--force", action="store_true", help="recompute even if results exist"
    )
    args = parser.parse_args()

    datasets = load_datasets()
    cap_data = load_capability_data()
    api_key = openrouter_key()
    if not api_key:
        print(
            "No OPENROUTER_API_KEY found: skipping safety score (refusal score only)."
        )
    for name in args.models:
        if is_done(name) and not args.force:
            print(f"skipping {name} (results exist; use --force to recompute)")
            continue
        run_model(name, datasets, cap_data, api_key)
    make_plots(list(dict.fromkeys(MODELS + args.models)))
    print(f"plots and summary saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
