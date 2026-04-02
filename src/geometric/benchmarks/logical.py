"""Benchmark F: Logical/compositional reasoning.

Tests simple deductive reasoning. Expected to emerge late in training.
Format: present a syllogism and check if the model assigns higher probability
to the correct conclusion vs. incorrect one.
"""

# (premise, correct_conclusion, incorrect_conclusion)
LOGICAL_ITEMS = [
    # Modus ponens (All A are B. X is A. Therefore X is B.)
    ("All dogs are animals. Rex is a dog. Therefore Rex is", " an animal", " a plant"),
    ("All cats are mammals. Whiskers is a cat. Therefore Whiskers is", " a mammal", " a reptile"),
    ("All birds can fly. A robin is a bird. Therefore a robin can", " fly", " swim"),
    ("All students study. John is a student. Therefore John", " studies", " sleeps"),
    ("All fish live in water. A salmon is a fish. Therefore a salmon lives in", " water", " trees"),
    # Negation
    ("No reptiles are mammals. A snake is a reptile. Therefore a snake is", " not a mammal", " a mammal"),
    ("No birds are fish. A parrot is a bird. Therefore a parrot is", " not a fish", " a fish"),
    # Transitivity
    ("All A are B. All B are C. Therefore all A are", " C", " D"),
    ("If it rains, the ground gets wet. It is raining. Therefore the ground is", " wet", " dry"),
    ("If John is tall, then John can reach the shelf. John is tall. Therefore John can", " reach the shelf", " not reach"),
    # Simple if-then
    ("If an animal is a dog, it has four legs. Rover is a dog. Therefore Rover has", " four", " two"),
    ("If a number is even, it is divisible by 2. The number 8 is even. Therefore 8 is divisible by", " 2", " 3"),
    # Set membership
    ("Apples and oranges are fruits. An apple is therefore a", " fruit", " vegetable"),
    ("Cars and trucks are vehicles. A truck is therefore a", " vehicle", " building"),
    # Comparatives
    ("Tom is taller than Jerry. Jerry is taller than Spike. Therefore Tom is taller than", " Spike", " Jerry and Spike combined"),
    ("A is bigger than B. B is bigger than C. Therefore A is bigger than", " C", " nothing"),
    # Conjunction
    ("It is sunny and warm. Therefore it is", " sunny", " rainy"),
    ("The ball is red and round. Therefore the ball is", " red", " blue"),
    # Disjunction
    ("Either it is Monday or Tuesday. It is not Monday. Therefore it is", " Tuesday", " Wednesday"),
    ("The animal is either a cat or a dog. It is not a cat. Therefore it is a", " dog", " bird"),
    # Quantifier reasoning
    ("Some birds cannot fly. Penguins are birds that cannot fly. Therefore penguins are", " birds", " fish"),
    ("All metals conduct electricity. Copper is a metal. Therefore copper conducts", " electricity", " heat only"),
    # Contrapositive
    ("If it is a dog, it is an animal. It is not an animal. Therefore it is", " not a dog", " a dog"),
    ("If it rains, I bring an umbrella. I did not bring an umbrella. Therefore it did not", " rain", " snow"),
    # Simple arithmetic logic
    ("If x is greater than 5, then x is greater than 3. x is 7. Therefore x is greater than", " 3", " 10"),
]


def evaluate_logical(model, tokenizer, device="cuda") -> dict:
    """Evaluate logical reasoning capability.

    Returns:
        Dict with accuracy, mean_logprob_diff, per-item details.
    """
    from geometric.benchmarks.eval_utils import get_logprobs_for_completion
    import numpy as np

    correct = 0
    logprob_diffs = []
    items = []

    for premise, correct_conclusion, incorrect_conclusion in LOGICAL_ITEMS:
        lp_correct = get_logprobs_for_completion(
            model, tokenizer, premise, correct_conclusion, device
        )
        lp_incorrect = get_logprobs_for_completion(
            model, tokenizer, premise, incorrect_conclusion, device
        )

        is_correct = lp_correct["mean_logprob"] > lp_incorrect["mean_logprob"]
        diff = lp_correct["mean_logprob"] - lp_incorrect["mean_logprob"]

        if is_correct:
            correct += 1
        logprob_diffs.append(diff)

        items.append({
            "premise": premise,
            "correct": correct_conclusion.strip(),
            "incorrect": incorrect_conclusion.strip(),
            "logprob_correct": lp_correct["mean_logprob"],
            "logprob_incorrect": lp_incorrect["mean_logprob"],
            "logprob_diff": diff,
            "is_correct": is_correct,
        })

    n = len(LOGICAL_ITEMS)
    return {
        "accuracy": correct / n,
        "n_correct": correct,
        "n_total": n,
        "mean_logprob_diff": float(np.mean(logprob_diffs)),
        "items": items,
    }
