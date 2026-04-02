"""A1: Geometric transition detection + A2: Capability emergence detection.

Identifies training steps where geometric measures or behavioral metrics
undergo sharp changes. Uses both derivative-based and change-point detection.
"""

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import median_abs_deviation


def smooth_series(y: np.ndarray, window: int = 11, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing. Window must be odd and > polyorder."""
    if len(y) < window:
        window = max(polyorder + 2, len(y)) | 1  # ensure odd
    return savgol_filter(y, window, polyorder)


def numerical_derivatives(
    y: np.ndarray, x: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute first and second numerical derivatives."""
    if x is None:
        x = np.arange(len(y), dtype=float)
    dy = np.gradient(y, x)
    d2y = np.gradient(dy, x)
    return dy, d2y


def detect_inflection_points(
    y: np.ndarray,
    x: np.ndarray | None = None,
    k_mad: float = 3.0,
    smooth_window: int = 11,
) -> list[dict]:
    """Detect inflection points where |d²y/dx²| exceeds k * MAD.

    Args:
        y: Time series values.
        x: Time axis (e.g., training steps). Defaults to indices.
        k_mad: Threshold multiplier for median absolute deviation.
        smooth_window: Savitzky-Golay window size.

    Returns:
        List of dicts with 'index', 'x', 'magnitude', 'type' for each detected point.
    """
    if x is None:
        x = np.arange(len(y), dtype=float)

    y_smooth = smooth_series(y, smooth_window)
    dy, d2y = numerical_derivatives(y_smooth, x)

    mad = median_abs_deviation(d2y, nan_policy="omit")
    if mad < 1e-15:
        return []

    threshold = k_mad * mad
    candidates = np.where(np.abs(d2y) > threshold)[0]

    # Cluster nearby points (within 3 steps) and take the peak of each cluster
    transitions = []
    if len(candidates) == 0:
        return transitions

    clusters = []
    current_cluster = [candidates[0]]
    for i in range(1, len(candidates)):
        if candidates[i] - candidates[i - 1] <= 3:
            current_cluster.append(candidates[i])
        else:
            clusters.append(current_cluster)
            current_cluster = [candidates[i]]
    clusters.append(current_cluster)

    for cluster in clusters:
        peak_idx = cluster[np.argmax(np.abs(d2y[cluster]))]
        # Classify transition type
        # First-order: large jump in y itself
        # Second-order: continuous y but sharp d²y
        jump = abs(dy[peak_idx]) * (x[1] - x[0]) if len(x) > 1 else abs(dy[peak_idx])
        y_range = np.ptp(y_smooth) if np.ptp(y_smooth) > 0 else 1.0

        if jump / y_range > 0.1:
            trans_type = "first_order"
        else:
            trans_type = "second_order"

        transitions.append({
            "index": int(peak_idx),
            "x": float(x[peak_idx]),
            "d2y_magnitude": float(np.abs(d2y[peak_idx])),
            "dy_magnitude": float(np.abs(dy[peak_idx])),
            "type": trans_type,
        })

    return transitions


def detect_changepoints_ruptures(
    y: np.ndarray,
    model: str = "rbf",
    penalty: float | None = None,
    n_bkps: int | None = None,
    min_size: int = 5,
) -> list[int]:
    """Detect change-points using the ruptures library.

    Args:
        y: Time series values.
        model: Cost model ('rbf', 'l2', 'l1', 'normal').
        penalty: Penalty value for Pelt. If None and n_bkps is None, uses log(n).
        n_bkps: Number of breakpoints for Binseg. If None, uses Pelt with penalty.
        min_size: Minimum segment size.

    Returns:
        List of change-point indices (not including the last index).
    """
    import ruptures as rpt

    signal = y.reshape(-1, 1)

    if n_bkps is not None:
        # Binary segmentation with known number of breakpoints
        algo = rpt.Binseg(model=model, min_size=min_size).fit(signal)
        bkps = algo.predict(n_bkps=n_bkps)
    else:
        # Pelt: automatic number of breakpoints
        if penalty is None:
            penalty = np.log(len(y)) * np.var(y)
        algo = rpt.Pelt(model=model, min_size=min_size).fit(signal)
        bkps = algo.predict(pen=penalty)

    # ruptures returns breakpoints including the last index; remove it
    return [b for b in bkps if b < len(y)]


def detect_capability_emergence(
    accuracy: np.ndarray,
    steps: np.ndarray,
    chance_level: float = 0.5,
    epsilon: float = 0.05,
    sustained_window: int = 5,
) -> dict:
    """Detect when a capability "emerges" from a behavioral accuracy time series.

    Uses multiple methods and reports all:
    1. First sustained exceedance: first step where accuracy > chance + epsilon
       for `sustained_window` consecutive checkpoints.
    2. Sigmoid fit inflection point.
    3. Maximum acceleration (max d²acc/dt²).
    4. Change-point detection.

    Args:
        accuracy: Accuracy values at each checkpoint.
        steps: Training steps.
        chance_level: Baseline chance performance.
        epsilon: Margin above chance for "emergence."
        sustained_window: How many consecutive checkpoints must exceed threshold.

    Returns:
        Dict with emergence step estimates from each method.
    """
    results = {}

    # Method 1: First sustained exceedance
    threshold = chance_level + epsilon
    above = accuracy > threshold
    for i in range(len(above) - sustained_window + 1):
        if all(above[i:i + sustained_window]):
            results["sustained_exceedance"] = {
                "step": int(steps[i]),
                "index": int(i),
                "accuracy_at_emergence": float(accuracy[i]),
            }
            break
    if "sustained_exceedance" not in results:
        results["sustained_exceedance"] = {"step": None, "note": "never sustained above threshold"}

    # Method 2: Sigmoid fit
    try:
        from scipy.optimize import curve_fit

        def sigmoid(x, L, k, x0, b):
            return L / (1 + np.exp(-k * (x - x0))) + b

        # Normalize steps for fitting stability
        x_norm = (steps - steps.min()) / (steps.max() - steps.min())
        p0 = [accuracy.max() - accuracy.min(), 10.0, 0.5, accuracy.min()]
        bounds = ([0, 0.1, 0, -1], [2, 100, 1, 1])
        popt, _ = curve_fit(sigmoid, x_norm, accuracy, p0=p0, bounds=bounds, maxfev=5000)
        # Inflection point is at x0
        inflection_norm = popt[2]
        inflection_step = inflection_norm * (steps.max() - steps.min()) + steps.min()
        results["sigmoid_inflection"] = {
            "step": float(inflection_step),
            "params": {"L": popt[0], "k": popt[1], "x0_norm": popt[2], "b": popt[3]},
        }
    except Exception as e:
        results["sigmoid_inflection"] = {"step": None, "error": str(e)}

    # Method 3: Maximum acceleration
    y_smooth = smooth_series(accuracy)
    _, d2y = numerical_derivatives(y_smooth, steps.astype(float))
    max_accel_idx = np.argmax(d2y)
    results["max_acceleration"] = {
        "step": int(steps[max_accel_idx]),
        "index": int(max_accel_idx),
        "d2y": float(d2y[max_accel_idx]),
    }

    # Method 4: Change-point detection
    try:
        bkps = detect_changepoints_ruptures(accuracy, model="l2", n_bkps=2)
        cp_steps = [int(steps[b]) for b in bkps if b < len(steps)]
        results["changepoint"] = {"steps": cp_steps}
    except Exception as e:
        results["changepoint"] = {"steps": [], "error": str(e)}

    return results


def cross_validate_transitions(
    transitions_by_measure: dict[str, list[dict]],
    tolerance_steps: int = 2,
) -> list[dict]:
    """Find transitions confirmed by multiple geometric measures.

    Args:
        transitions_by_measure: Dict mapping measure name -> list of transition dicts.
        tolerance_steps: How many checkpoint indices apart transitions can be to be "same."

    Returns:
        List of confirmed transitions with which measures support each.
    """
    # Collect all transition indices
    all_transitions = []
    for measure, transitions in transitions_by_measure.items():
        for t in transitions:
            all_transitions.append({"measure": measure, **t})

    if not all_transitions:
        return []

    # Sort by index
    all_transitions.sort(key=lambda t: t["index"])

    # Cluster nearby transitions
    clusters = []
    current = [all_transitions[0]]

    for t in all_transitions[1:]:
        if t["index"] - current[-1]["index"] <= tolerance_steps:
            current.append(t)
        else:
            clusters.append(current)
            current = [t]
    clusters.append(current)

    # Only keep clusters with 2+ measures
    confirmed = []
    for cluster in clusters:
        measures = set(t["measure"] for t in cluster)
        if len(measures) >= 2:
            # Representative: the transition with largest magnitude
            best = max(cluster, key=lambda t: t.get("d2y_magnitude", 0))
            confirmed.append({
                "index": best["index"],
                "x": best["x"],
                "supporting_measures": sorted(measures),
                "n_measures": len(measures),
                "type": best.get("type", "unknown"),
            })

    return confirmed
