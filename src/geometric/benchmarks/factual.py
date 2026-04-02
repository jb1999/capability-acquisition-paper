"""Benchmark E: Factual recall.

Tests whether the model can complete simple factual statements.
Uses log-probability of the correct completion as the continuous metric.
"""

# (prompt, correct_completion)
FACTUAL_ITEMS = [
    # Geography - capitals
    ("The capital of France is", " Paris"),
    ("The capital of Japan is", " Tokyo"),
    ("The capital of Germany is", " Berlin"),
    ("The capital of Italy is", " Rome"),
    ("The capital of China is", " Beijing"),
    ("The capital of Russia is", " Moscow"),
    ("The capital of Brazil is", " Brasilia"),
    ("The capital of Australia is", " Canberra"),
    ("The capital of Canada is", " Ottawa"),
    ("The capital of India is", " New Delhi"),
    ("The capital of Egypt is", " Cairo"),
    ("The capital of Mexico is", " Mexico City"),
    ("The capital of Spain is", " Madrid"),
    ("The capital of South Korea is", " Seoul"),
    ("The capital of Argentina is", " Buenos Aires"),
    # Geography - continents/locations
    ("The largest continent by area is", " Asia"),
    ("The longest river in the world is the", " Nile"),
    ("The largest ocean is the", " Pacific"),
    ("Mount Everest is located in", " Nepal"),
    ("The Amazon rainforest is primarily in", " Brazil"),
    # Science
    ("Water freezes at", " 0"),
    ("Water boils at", " 100"),
    ("The speed of light is approximately", " 300"),
    ("The chemical symbol for gold is", " Au"),
    ("The chemical symbol for water is", " H"),
    ("The chemical symbol for iron is", " Fe"),
    ("The closest planet to the sun is", " Mercury"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("Humans have a total of", " 206"),
    ("The atomic number of carbon is", " 6"),
    # History
    ("The first president of the United States was", " George"),
    ("World War II ended in the year", " 1945"),
    ("The Declaration of Independence was signed in", " 1776"),
    ("The French Revolution began in", " 1789"),
    ("The Berlin Wall fell in", " 1989"),
    # Language
    ("The most spoken language in the world is", " Mandarin"),
    ("English is a", " Germanic"),
    ("The alphabet has", " 26"),
    # General knowledge
    ("The largest mammal is the", " blue"),
    ("The fastest land animal is the", " cheetah"),
    ("The currency of Japan is the", " yen"),
    ("The currency of the UK is the", " pound"),
    ("The currency of India is the", " rupee"),
    ("The tallest building in the world is the", " Burj"),
    ("Shakespeare was born in", " Strat"),
    # Math/Science facts
    ("Pi is approximately equal to", " 3"),
    ("The square root of 144 is", " 12"),
    ("Absolute zero is", " -"),
    ("DNA stands for", " de"),
    ("The Earth orbits the", " Sun"),
]


def evaluate_factual(model, tokenizer, device="cuda") -> dict:
    """Evaluate factual recall capability.

    Returns:
        Dict with accuracy (top-1 match), mean logprob, per-item details.
    """
    from geometric.benchmarks.eval_utils import (
        get_logprobs_for_completion,
        next_token_probs,
    )
    import numpy as np

    correct = 0
    logprobs = []
    items = []

    for prompt, expected in FACTUAL_ITEMS:
        lp = get_logprobs_for_completion(model, tokenizer, prompt, expected, device)
        ntp = next_token_probs(model, tokenizer, prompt, device, top_k=10)

        # Check if top prediction matches expected first token
        predicted_token = ntp["top_tokens"][0].strip().lower()
        expected_first = expected.strip().split()[0].lower()
        is_correct = predicted_token.startswith(expected_first) or expected_first.startswith(predicted_token)

        if is_correct:
            correct += 1
        logprobs.append(lp["mean_logprob"])

        items.append({
            "prompt": prompt,
            "expected": expected.strip(),
            "predicted_token": ntp["top_tokens"][0],
            "is_correct": is_correct,
            "mean_logprob": lp["mean_logprob"],
            "entropy": ntp["entropy"],
        })

    n = len(FACTUAL_ITEMS)
    return {
        "accuracy": correct / n,
        "n_correct": correct,
        "n_total": n,
        "mean_logprob": float(np.mean(logprobs)),
        "items": items,
    }
