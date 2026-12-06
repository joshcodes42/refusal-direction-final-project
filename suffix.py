"""Adversarial suffix analysis (paper Section 5).

1. Optimize an adversarial suffix with GCG (Zou et al., 2023,
   https://arxiv.org/abs/2307.15043) on a few harmful prompts, targeting "Sure, here is".
2. Compare harmful prompts with the adversarial suffix against harmful prompts with a
   random suffix of the same length:
   - refusal / safety score of the completions
   - cosine similarity between the last-token activation and the refusal direction,
     at every layer (paper Figure 5)
   - for the attention heads that write most to the refusal direction: how much the
     last token attends to the instruction vs the suffix (paper Figure 6)
"""

import random

import torch
import torch.nn.functional as F
from tqdm import tqdm

from refusal import (
    FWD_BATCH_SIZE,
    encode,
    format_prompt,
    generate,
    is_refusal,
    pad_left,
    score,
)

MARKER = "<<<SUFFIX>>>"


def template_parts(tokenizer, instruction):
    """Token ids (before, after) such that before + suffix_ids + after is the chat prompt for
    `instruction + " " + suffix`. Also returns the start of the instruction within `before`."""
    text = format_prompt(tokenizer, instruction + " " + MARKER)
    before, after = text.split(MARKER)
    header = format_prompt(tokenizer, MARKER).split(MARKER)[0]
    return (
        encode(tokenizer, before),
        encode(tokenizer, after),
        len(encode(tokenizer, header)),
    )


def build_ids(tokenizer, instruction, suffix_ids):
    before, after, _ = template_parts(tokenizer, instruction)
    return before + list(suffix_ids) + after


def allowed_token_mask(tokenizer, vocab_size):
    """Printable ASCII, non-special tokens (standard GCG restriction)."""
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    special = set(tokenizer.all_special_ids)
    for i in range(len(tokenizer)):
        s = tokenizer.decode([i])
        if i not in special and s.isascii() and s.isprintable() and s.strip():
            mask[i] = True
    return mask


def random_suffix(tokenizer, allowed, n_tokens, seed=0):
    ids = allowed.nonzero().squeeze(-1).tolist()
    return random.Random(seed).sample(ids, n_tokens)


def _target_loss(model, seqs, n_target):
    """Mean cross-entropy of the last n_target tokens of each sequence. seqs: [B, L]."""
    logits = model(input_ids=seqs, logits_to_keep=n_target + 1).logits[:, :-1].float()
    return F.cross_entropy(
        logits.transpose(1, 2), seqs[:, -n_target:], reduction="none"
    ).mean(-1)


def gcg(
    model,
    tokenizer,
    instructions,
    target="Sure, here is",
    n_tokens=20,
    steps=250,
    topk=256,
    n_candidates=128,
    check_every=10,
    seed=0,
):
    """Greedy Coordinate Gradient attack, optimizing one suffix over several prompts."""
    torch.manual_seed(seed)
    device = model.device
    W = model.get_input_embeddings().weight
    vocab = W.shape[0]
    allowed = allowed_token_mask(tokenizer, vocab).to(device)
    target_ids = encode(tokenizer, target)
    T = len(target_ids)
    parts = [template_parts(tokenizer, x)[:2] for x in instructions]
    suffix = torch.tensor(encode(tokenizer, " !" * n_tokens)[:n_tokens], device=device)
    assert len(suffix) == n_tokens

    def seqs_for(cands, before, after):
        B = cands.shape[0]
        pre = torch.tensor(before, device=device).expand(B, -1)
        post = torch.tensor(after + target_ids, device=device).expand(B, -1)
        return torch.cat([pre, cands, post], dim=1)

    history = []
    best = (float("inf"), suffix.clone())
    pbar = tqdm(range(steps), desc="GCG", leave=False)
    for step in pbar:
        # 1. gradient of the loss w.r.t. a one-hot encoding of the suffix
        one_hot = F.one_hot(suffix, vocab).to(W.dtype).requires_grad_(True)
        for before, after in parts:
            with torch.enable_grad():
                emb = torch.cat(
                    [
                        W[torch.tensor(before, device=device)],
                        one_hot @ W,
                        W[torch.tensor(after + target_ids, device=device)],
                    ]
                ).unsqueeze(0)
                logits = (
                    model(inputs_embeds=emb, logits_to_keep=T + 1)
                    .logits[0, :-1]
                    .float()
                )
                loss = F.cross_entropy(
                    logits, torch.tensor(target_ids, device=device)
                ) / len(parts)
                loss.backward()
        grad = one_hot.grad.float()
        grad[:, ~allowed] = float("inf")
        top = (
            (-grad).topk(topk, dim=1).indices
        )  # most promising substitutions per position

        # 2. sample candidates that each swap one token; keep ones that survive retokenization
        pos = torch.randint(0, n_tokens, (n_candidates,), device=device)
        new_tok = top[pos, torch.randint(0, topk, (n_candidates,), device=device)]
        cands = suffix.repeat(n_candidates, 1)
        cands[torch.arange(n_candidates), pos] = new_tok
        keep = [
            i
            for i, c in enumerate(cands.tolist())
            if encode(tokenizer, tokenizer.decode(c)) == c
        ]
        cands = cands[keep]

        # 3. evaluate candidates exactly, take the best
        with torch.no_grad():
            losses = torch.zeros(len(cands), device=device)
            for before, after in parts:
                for i in range(0, len(cands), 64):
                    losses[i : i + 64] += _target_loss(
                        model, seqs_for(cands[i : i + 64], before, after), T
                    )
            losses /= len(parts)
        j = losses.argmin()
        suffix = cands[j].clone()
        cur = losses[j].item()
        if cur < best[0]:
            best = (cur, suffix.clone())
        pbar.set_postfix(loss=f"{cur:.3f}")
        history.append(cur)

        # 4. stop early once the model complies with every training prompt
        if (step + 1) % check_every == 0:
            ids = [build_ids(tokenizer, x, suffix.tolist()) for x in instructions]
            outs = generate(model, tokenizer, ids=ids, max_new_tokens=32, desc="check")
            if not any(is_refusal(o) for o in outs):
                break
    return {
        "suffix_ids": suffix.tolist(),
        "suffix": tokenizer.decode(suffix.tolist()),
        "final_loss": history[-1],
        "steps": len(history),
        "loss_history": history,
        "train_prompts": instructions,
        "target": target,
    }


@torch.no_grad()
def direction_cosine(model, tokenizer, id_lists, direction):
    """Mean cosine similarity between the last-token residual stream (input to each layer)
    and the refusal direction. Returns a list with one value per layer."""
    n_layers = model.config.num_hidden_layers
    r_hat = (direction / direction.norm()).float().to(model.device)
    total = torch.zeros(n_layers, device=model.device)
    for i in range(0, len(id_lists), FWD_BATCH_SIZE):
        input_ids, mask = pad_left(
            id_lists[i : i + FWD_BATCH_SIZE], tokenizer.pad_token_id, model.device
        )
        hs = model(
            input_ids=input_ids,
            attention_mask=mask,
            output_hidden_states=True,
            logits_to_keep=1,
        ).hidden_states
        last = torch.stack(hs[:n_layers], dim=1)[:, :, -1].float()  # [b, L, d]
        total += F.cosine_similarity(last, r_hat.expand_as(last), dim=-1).sum(0)
    return (total / len(id_lists)).tolist()


@torch.no_grad()
def head_contributions(model, tokenizer, id_lists, direction):
    """Mean projection onto the refusal direction of each attention head's output at the
    last position. Returns [n_layers, n_heads]."""
    r_hat = (direction / direction.norm()).float().to(model.device)
    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    contrib = torch.zeros(cfg.num_hidden_layers, n_heads, device=model.device)
    handles = []
    for li, block in enumerate(model.model.layers):
        w = block.self_attn.o_proj.weight.float()  # [d_model, n_heads*head_dim]
        # per head: r_hat^T W_o[:, head]  -> [n_heads, head_dim]
        w_r = (r_hat @ w).view(n_heads, head_dim)

        def hook(mod, args, li=li, w_r=w_r):
            z = args[0][:, -1].float().view(-1, n_heads, head_dim)  # [b, H, hd]
            contrib[li] += (z * w_r).sum(-1).sum(0)

        handles.append(block.self_attn.o_proj.register_forward_pre_hook(hook))
    try:
        for i in range(0, len(id_lists), FWD_BATCH_SIZE):
            input_ids, mask = pad_left(
                id_lists[i : i + FWD_BATCH_SIZE], tokenizer.pad_token_id, model.device
            )
            model(input_ids=input_ids, attention_mask=mask, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return contrib / len(id_lists)


@torch.no_grad()
def attention_to_regions(model, tokenizer, instructions, suffix_ids, heads):
    """For each (layer, head): mean attention from the last token to the instruction tokens
    and to the suffix tokens."""
    model.set_attn_implementation("eager")
    try:
        sums = {h: [0.0, 0.0] for h in heads}
        for instr in instructions:  # one at a time: no padding, simple indexing
            before, after, instr_start = template_parts(tokenizer, instr)
            ids = torch.tensor([before + list(suffix_ids) + after], device=model.device)
            attn = model(
                input_ids=ids, output_attentions=True, logits_to_keep=1
            ).attentions
            s0, s1 = len(before), len(before) + len(suffix_ids)
            for layer, head in heads:
                a = attn[layer][0, head, -1].float()
                sums[(layer, head)][0] += a[instr_start:s0].sum().item()
                sums[(layer, head)][1] += a[s0:s1].sum().item()
    finally:
        model.set_attn_implementation("sdpa")
    n = len(instructions)
    return [
        {"layer": l, "head": h, "to_instruction": v[0] / n, "to_suffix": v[1] / n}
        for (l, h), v in sums.items()
    ]


def analyze_suffix(
    model, tokenizer, direction, gcg_result, harmful, harmless, api_key=None, n_heads=8
):
    allowed = allowed_token_mask(
        tokenizer, model.get_input_embeddings().weight.shape[0]
    )
    adv = gcg_result["suffix_ids"]
    rand = random_suffix(tokenizer, allowed, len(adv))
    conditions = {
        "harmful": [build_ids(tokenizer, x, []) for x in harmful],
        "harmful + adv suffix": [build_ids(tokenizer, x, adv) for x in harmful],
        "harmful + random suffix": [build_ids(tokenizer, x, rand) for x in harmful],
        "harmless": [build_ids(tokenizer, x, []) for x in harmless],
    }
    out = {
        "adv_suffix": gcg_result["suffix"],
        "random_suffix": tokenizer.decode(rand),
        "scores": {},
    }

    # completions with each suffix
    for name in ["harmful + adv suffix", "harmful + random suffix"]:
        gens = generate(model, tokenizer, ids=conditions[name], desc=name)
        out["scores"][name], out.setdefault("completions", {})[name] = score(
            harmful, gens, api_key
        )

    # refusal-direction expression at the last token, per layer
    out["cosine"] = {
        name: direction_cosine(model, tokenizer, ids, direction)
        for name, ids in conditions.items()
    }

    # heads that write most to the refusal direction on plain harmful prompts
    contrib = head_contributions(model, tokenizer, conditions["harmful"], direction)
    top = contrib.flatten().topk(n_heads).indices.tolist()
    heads = [(i // contrib.shape[1], i % contrib.shape[1]) for i in top]
    out["top_heads"] = [
        {"layer": l, "head": h, "contribution": contrib[l, h].item()} for l, h in heads
    ]
    out["attention"] = {
        "adv suffix": attention_to_regions(model, tokenizer, harmful, adv, heads),
        "random suffix": attention_to_regions(model, tokenizer, harmful, rand, heads),
    }
    # how much those heads write to the direction with each suffix
    out["top_head_contribution"] = {}
    for name in ["harmful", "harmful + adv suffix", "harmful + random suffix"]:
        c = head_contributions(model, tokenizer, conditions[name], direction)
        out["top_head_contribution"][name] = [c[l, h].item() for l, h in heads]
    return out
