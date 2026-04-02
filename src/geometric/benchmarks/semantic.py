"""Benchmark B: Semantic association — Word analogies.

Tests whether the model can complete word analogies by assigning higher
probability to the correct completion. Uses a forced-choice format.

Format: "man is to woman as king is to" → [queen vs. other]
"""

# (prompt, correct_completion, distractor_completions)
# We test by comparing logprob of correct vs. each distractor
ANALOGY_ITEMS = [
    # Gender analogies
    ("man is to woman as king is to", " queen", [" prince", " duke", " lord"]),
    ("boy is to girl as brother is to", " sister", [" cousin", " mother", " aunt"]),
    ("father is to mother as uncle is to", " aunt", [" cousin", " nephew", " niece"]),
    ("husband is to wife as groom is to", " bride", [" maid", " guest", " priest"]),
    ("he is to she as his is to", " her", [" him", " its", " their"]),
    # Antonym analogies
    ("hot is to cold as big is to", " small", [" large", " huge", " tiny"]),
    ("up is to down as left is to", " right", [" wrong", " straight", " center"]),
    ("fast is to slow as bright is to", " dim", [" dark", " light", " dull"]),
    ("happy is to sad as rich is to", " poor", [" wealthy", " broke", " cheap"]),
    ("open is to close as start is to", " stop", [" begin", " end", " finish"]),
    # Part-whole
    ("finger is to hand as toe is to", " foot", [" leg", " shoe", " ankle"]),
    ("page is to book as brick is to", " wall", [" house", " floor", " stone"]),
    ("leaf is to tree as petal is to", " flower", [" stem", " root", " garden"]),
    # Category membership
    ("dog is to animal as rose is to", " flower", [" plant", " tree", " garden"]),
    ("car is to vehicle as shirt is to", " clothing", [" fabric", " cotton", " fashion"]),
    ("hammer is to tool as violin is to", " instrument", [" music", " string", " orchestra"]),
    # Functional analogies
    ("eye is to see as ear is to", " hear", [" sound", " listen", " speak"]),
    ("pen is to write as knife is to", " cut", [" stab", " slice", " cook"]),
    ("bird is to fly as fish is to", " swim", [" water", " ocean", " dive"]),
    # Degree / intensity
    ("warm is to hot as cool is to", " cold", [" warm", " ice", " freeze"]),
    ("like is to love as dislike is to", " hate", [" anger", " fury", " spite"]),
    # Spatial
    ("floor is to ceiling as bottom is to", " top", [" up", " above", " high"]),
    # Material
    ("wood is to table as metal is to", " car", [" iron", " steel", " gold"]),
    # National capitals
    ("France is to Paris as Germany is to", " Berlin", [" Munich", " Hamburg", " Frankfurt"]),
    ("Japan is to Tokyo as China is to", " Beijing", [" Shanghai", " Hong Kong", " Taipei"]),
    ("Italy is to Rome as Spain is to", " Madrid", [" Barcelona", " Seville", " Lisbon"]),
    ("USA is to Washington as UK is to", " London", [" Manchester", " Edinburgh", " Dublin"]),
    # Tense
    ("run is to ran as eat is to", " ate", [" eaten", " eating", " eats"]),
    ("go is to went as come is to", " came", [" coming", " comes", " gone"]),
    ("sing is to sang as drink is to", " drank", [" drunk", " drinking", " drinks"]),
]


def evaluate_semantic(model, tokenizer, device="cuda") -> dict:
    """Evaluate word analogy capability.

    For each analogy, we compare the logprob of the correct completion against
    each distractor. The item is "correct" if the correct completion has the
    highest logprob among all options.

    Returns:
        Dict with accuracy, mean_logprob_margin, per-item details.
    """
    from geometric.benchmarks.eval_utils import get_logprobs_for_completion
    import numpy as np

    correct = 0
    margins = []
    items = []

    for prompt, correct_completion, distractors in ANALOGY_ITEMS:
        all_options = [correct_completion] + distractors
        logprobs = []

        for option in all_options:
            lp = get_logprobs_for_completion(model, tokenizer, prompt, option, device)
            logprobs.append(lp["mean_logprob"])

        predicted_idx = int(np.argmax(logprobs))
        is_correct = predicted_idx == 0  # correct is always first
        margin = logprobs[0] - max(logprobs[1:])  # margin over best distractor

        if is_correct:
            correct += 1
        margins.append(margin)

        items.append({
            "prompt": prompt,
            "correct": correct_completion.strip(),
            "predicted": all_options[predicted_idx].strip(),
            "is_correct": is_correct,
            "margin": margin,
            "logprobs": dict(zip([o.strip() for o in all_options], logprobs)),
        })

    n = len(ANALOGY_ITEMS)
    return {
        "accuracy": correct / n,
        "n_correct": correct,
        "n_total": n,
        "mean_margin": float(np.mean(margins)),
        "items": items,
    }
