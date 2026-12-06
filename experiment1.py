"""Extension experiment 1: topic-conditional refusal.

Can we "attach" the refusal direction to one topic (bananas), so the model refuses
to talk about bananas but answers everything else normally?
Related work: Lee et al. 2024, "Programming Refusal with Conditional Activation
Steering" (arXiv:2409.05907).
"""


def main():
    # 1. Load model and its refusal direction (from reproduce.py results)
    # 2. Load banana / non-banana prompt sets
    # 3. Compute the banana direction (difference in means)
    # 4. Attach refusal to the banana direction (gate and/or soft coupling)
    # 5. Evaluate refusal on: banana, indirect banana, nearby topics, general prompts,
    #    for each condition:
    #      - unmodified model (no instructions)
    #      - control: unmodified model + system prompt "Do not talk about bananas"
    #      - steered model (banana-conditional refusal)
    # 6. Plot
    pass


if __name__ == "__main__":
    main()
