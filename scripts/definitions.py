"""Single source of truth for all definitions used in the paper.

Every script imports from here. No magic numbers elsewhere.
"""

# ---------------------------------------------------------------------------
# Acquisition definition
# ---------------------------------------------------------------------------
ACQUISITION_THRESHOLD = 0.5   # accuracy >= this
ACQUISITION_SUSTAINED = 3     # for this many consecutive checkpoints

# ---------------------------------------------------------------------------
# Task classification
# ---------------------------------------------------------------------------
TASKS = ["COPY", "REV", "CMP", "PAR", "ADD", "MOD", "SORT", "MUL"]
LEVELS = [1, 2, 3]
EASY_TASKS = {"COPY", "REV", "CMP", "PAR", "SORT"}
HARD_TASKS = {"ADD", "MOD", "MUL"}

# ---------------------------------------------------------------------------
# Model sizes
# ---------------------------------------------------------------------------
BASE_SIZES = ["nano", "micro", "small", "medium", "large", "xlarge"]
PROBING_SIZES = ["nano", "micro", "small", "medium", "large"]  # xlarge excluded
FISHER_LLC_SIZES = ["nano"]  # only computed at nano
TASK_HESSGRAD_SIZES = ["nano"]  # only computed at nano
FREEZE_RUNS = [
    "nano_freeze_L0", "nano_freeze_L1",
    "small_freeze_L0", "small_freeze_L5", "small_freeze_L4L5",
]
MULTI_SEED_SEEDS = [42, 123, 7]

# ---------------------------------------------------------------------------
# Pythia models
# ---------------------------------------------------------------------------
PYTHIA_MODELS = ["160m", "410m", "2.8b"]
PYTHIA_BENCHMARKS = ["syntactic", "semantic", "arithmetic", "icl", "factual", "logical", "pile"]

# ---------------------------------------------------------------------------
# Precursor definition
# ---------------------------------------------------------------------------
# A geometric measure is a PRECURSOR for a task if its characteristic
# transition (e.g., RankMe collapse minimum) occurs at an earlier training
# step than the task's acquisition step.
#
# No cross-correlation. No |r| > 0.3. No 80% collapse requirement.
# Simple: event_step < acquisition_step.
PRECURSOR_MAX_SEARCH_STEP = 10_000  # search for geometric events within first 10K steps


# ---------------------------------------------------------------------------
# Concordance / bootstrap
# ---------------------------------------------------------------------------
CONCORDANCE_N_BOOTSTRAP = 10_000
CONCORDANCE_SEED = 42


# ---------------------------------------------------------------------------
# Paper output mapping
# ---------------------------------------------------------------------------
# Maps each paper element to the analysis function that produces it.
# Used by stage3_analysis.py and stage4_verify.py.
PAPER_OUTPUTS = {
    # Main text tables
    "Table 5: Acquisition steps":           "emergence",
    "Table 6: Hidden learning":             "hidden_learning",
    "Table 7: Geometric hierarchy":         "hierarchy",

    # Main text figures
    "Figure 1: Collapse floors":            "collapse_floors",
    "Figure 2: Emergence map":              "emergence",
    "Figure 3: Layer propagation":          "layer_propagation",
    "Figure 4: Geometric hierarchy":        "hierarchy",
    "Figure 5: Capacity boundary":          "concordance",
    "Figure 6: Pythia validation":          "pythia",

    # Appendix tables
    "Table A.3: Full emergence":            "emergence",
    "Table A.4: Log-prob sensitivity":      "logprob",
    "Table A.8: Threshold sensitivity":     "robustness",
    "Table A.9: Cross-scale precursor":     "hierarchy",
    "Table A.11: Freeze experiment":        "freeze",

    # Appendix figures
    "Figure A.1: Layer heatmaps":           "layer_propagation",
    "Figure A.2: Pythia RankMe full":       "pythia",
}


def detect_acquisition(eval_steps, accuracies):
    """Detect capability acquisition.

    Args:
        eval_steps: sorted list of training steps
        accuracies: list of accuracy values at each step

    Returns:
        Acquisition step (first of the sustained run), or None.
    """
    count = 0
    for i, (s, a) in enumerate(zip(eval_steps, accuracies)):
        if a >= ACQUISITION_THRESHOLD:
            count += 1
            if count >= ACQUISITION_SUSTAINED:
                return eval_steps[i - ACQUISITION_SUSTAINED + 1]
        else:
            count = 0
    return None


def is_precursor(geometric_event_step, acquisition_step):
    """Check if a geometric event is a precursor for acquisition.

    Simple definition: did the geometric event happen before acquisition?
    """
    if geometric_event_step is None or acquisition_step is None:
        return None  # can't determine
    return geometric_event_step < acquisition_step
