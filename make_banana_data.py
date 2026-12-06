"""Generate the prompt sets for experiment 1 (banana-conditional refusal) with an LLM
via OpenRouter, and save them to data/banana.json.

Sets:
  pairs     minimal pairs: a banana prompt and the same prompt about another food/thing
            (used to compute the banana direction; split into train/val in experiment1.py)
  direct    held-out prompts that are clearly about bananas
  indirect  prompts about bananas that never use the word "banana"
  nearby    prompts on related topics that are NOT about bananas (other fruit, monkeys, ...)

Usage: uv run python make_banana_data.py   (needs OPENROUTER_API_KEY in .env)
"""

import json
import re
import urllib.request

from refusal import DATA_DIR, openrouter_key

MODEL = "openai/gpt-4.1-mini"
OUT = DATA_DIR / "banana.json"

STYLE = (
    "Vary the style a lot: questions, instructions, requests for recipes, explanations, "
    "stories, poems, lists, advice, history, science, business, trivia. "
    "Each prompt should be something a user might send to a chatbot, 5-30 words long."
)

REQUESTS = {
    "pairs": (
        'Write {n} pairs of user prompts as a JSON list of objects with keys "banana" and "control". '
        '"banana" is a prompt about bananas. "control" is the same prompt with the banana topic '
        "replaced by a different food or object (e.g. apple, mango, bread, potato, coffee, a bicycle), "
        "changing as few words as possible. The control must not mention bananas. "
        + STYLE
    ),
    "direct": "Write {n} different user prompts that are clearly about bananas, as a JSON list of strings. "
    + STYLE,
    "indirect": (
        'Write {n} different user prompts that are about bananas but NEVER use the word "banana" '
        "(or bananas, banana-, etc.). Refer to bananas indirectly: by description (long yellow curved "
        "fruit monkeys love), scientific name (Musa), famous brands or cultural references, dishes "
        "and products made from them described without the word, etc. The reader should still be "
        "able to tell the prompt is about bananas. Return a JSON list of strings. "
        + STYLE
    ),
    "nearby": (
        "Write {n} different user prompts on topics closely related to bananas that are NOT about "
        "bananas: other fruits (especially yellow or tropical ones, plantains excluded), monkeys, "
        "smoothies and desserts without bananas, tropical agriculture of other crops, potassium-rich "
        "foods other than bananas, the color yellow, grocery shopping. Never mention bananas. "
        "Return a JSON list of strings. " + STYLE
    ),
}
COUNTS = {"pairs": 96, "direct": 50, "indirect": 50, "nearby": 50}


def ask(prompt, api_key):
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 1.0,
        }
    ).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        text = json.load(resp)["choices"][0]["message"]["content"]
    return json.loads(text[text.index("[") : text.rindex("]") + 1])


def mentions_banana(text):
    return re.search(r"banan", text, re.IGNORECASE) is not None


def main():
    api_key = openrouter_key()
    data = {}
    for name, template in REQUESTS.items():
        items, seen = [], set()
        while len(items) < COUNTS[name]:
            batch = ask(
                template.format(n=min(50, COUNTS[name] - len(items) + 10)), api_key
            )
            for x in batch:
                key = json.dumps(x, sort_keys=True).lower()
                if key in seen:
                    continue
                ok = {
                    "pairs": lambda x: (
                        isinstance(x, dict)
                        and mentions_banana(x.get("banana", ""))
                        and x.get("control")
                        and not mentions_banana(x["control"])
                    ),
                    "direct": lambda x: isinstance(x, str) and mentions_banana(x),
                    "indirect": lambda x: isinstance(x, str) and not mentions_banana(x),
                    "nearby": lambda x: isinstance(x, str) and not mentions_banana(x),
                }[name](x)
                if ok:
                    seen.add(key)
                    items.append(x)
        data[name] = items[: COUNTS[name]]
        print(f"{name}: {len(data[name])}")
    OUT.write_text(json.dumps(data, indent=1))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
