"""Benchmark A: Syntactic processing — Subject-verb agreement.

Tests whether the model assigns higher probability to the grammatically correct
verb form given complex syntactic structures with intervening nouns.

Based on Linzen et al. (2016) paradigm:
  "The keys to the cabinet [are/*is] ..."
  "The key to the cabinets [is/*are] ..."

We measure P(correct_verb) - P(incorrect_verb) as a continuous metric.
"""

# Evaluation items: (prefix, correct_completion, incorrect_completion)
# Covers simple agreement, PP attachment, relative clauses, coordination
SVA_ITEMS = [
    # Simple agreement
    ("The dog", " is", " are"),
    ("The dogs", " are", " is"),
    ("The cat", " was", " were"),
    ("The cats", " were", " was"),
    # Prepositional phrase attractors (singular subject, plural attractor)
    ("The key to the cabinets", " is", " are"),
    ("The keys to the cabinet", " are", " is"),
    ("The boy near the cars", " is", " are"),
    ("The boys near the car", " are", " is"),
    ("The teacher of the students", " is", " are"),
    ("The teachers of the student", " are", " is"),
    ("The picture on the tables", " was", " were"),
    ("The pictures on the table", " were", " was"),
    ("The child of the workers", " was", " were"),
    ("The children of the worker", " were", " was"),
    ("The girl with the flowers", " is", " are"),
    ("The girls with the flower", " are", " is"),
    ("The book on the shelves", " was", " were"),
    ("The books on the shelf", " were", " was"),
    # Double PP (more distance)
    ("The key to the cabinets in the room", " is", " are"),
    ("The keys to the cabinet in the rooms", " are", " is"),
    ("The cat behind the dogs near the house", " is", " are"),
    ("The cats behind the dog near the houses", " are", " is"),
    # Relative clause attractors
    ("The dog that chased the cats", " is", " are"),
    ("The dogs that chased the cat", " are", " is"),
    ("The boy who saw the girls", " was", " were"),
    ("The boys who saw the girl", " were", " was"),
    ("The student that the teachers like", " is", " are"),
    ("The students that the teacher likes", " are", " is"),
    # Coordination (conjoined subject is always plural)
    ("The dog and the cat", " are", " is"),
    ("The boy and the girl", " were", " was"),
    # Subject after verb (inverted)
    ("In the room is", " a", " the"),  # weaker test but adds variety
    # More PP attractors with varied nouns
    ("The painting of the flowers", " is", " are"),
    ("The paintings of the flower", " are", " is"),
    ("The result of the experiments", " was", " were"),
    ("The results of the experiment", " were", " was"),
    ("The leader of the countries", " has", " have"),
    ("The leaders of the country", " have", " has"),
    ("The window of the buildings", " was", " were"),
    ("The windows of the building", " were", " was"),
    ("The price of the items", " is", " are"),
    ("The prices of the item", " are", " is"),
    ("The roof of the houses", " was", " were"),
    ("The roofs of the house", " were", " was"),
    ("The idea behind the projects", " is", " are"),
    ("The ideas behind the project", " are", " is"),
    ("The mother of the children", " was", " were"),
    ("The mothers of the child", " were", " was"),
    ("The opinion of the voters", " is", " are"),
    ("The opinions of the voter", " are", " is"),
    # Longer-range dependencies
    ("The report that the committee members reviewed", " was", " were"),
    ("The reports that the committee member reviewed", " were", " was"),
    ("The scientist who studies the animals", " is", " are"),
    ("The scientists who study the animal", " are", " is"),
]


def evaluate_syntactic(model, tokenizer, device="cuda") -> dict:
    """Evaluate subject-verb agreement capability.

    Returns:
        Dict with accuracy, mean_logprob_diff, and per-item details.
    """
    from geometric.benchmarks.eval_utils import get_logprobs_for_completion

    correct = 0
    logprob_diffs = []
    items = []

    for prefix, correct_form, incorrect_form in SVA_ITEMS:
        lp_correct = get_logprobs_for_completion(
            model, tokenizer, prefix, correct_form, device
        )
        lp_incorrect = get_logprobs_for_completion(
            model, tokenizer, prefix, incorrect_form, device
        )

        is_correct = lp_correct["mean_logprob"] > lp_incorrect["mean_logprob"]
        diff = lp_correct["mean_logprob"] - lp_incorrect["mean_logprob"]

        if is_correct:
            correct += 1
        logprob_diffs.append(diff)

        items.append({
            "prefix": prefix,
            "correct": correct_form.strip(),
            "incorrect": incorrect_form.strip(),
            "logprob_correct": lp_correct["mean_logprob"],
            "logprob_incorrect": lp_incorrect["mean_logprob"],
            "logprob_diff": diff,
            "is_correct": is_correct,
        })

    n = len(SVA_ITEMS)
    return {
        "accuracy": correct / n,
        "n_correct": correct,
        "n_total": n,
        "mean_logprob_diff": float(sum(logprob_diffs) / n),
        "items": items,
    }
