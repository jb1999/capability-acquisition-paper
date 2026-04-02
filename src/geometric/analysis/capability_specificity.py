"""A4: Capability specificity analysis (RQ3).

Tests whether different capabilities have distinct geometric fingerprints.
Extracts geometric signatures around each emergence event, clusters them,
and measures alignment with capability type.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut


def extract_geometric_fingerprint(
    geometric_series: dict[str, np.ndarray],
    steps: np.ndarray,
    emergence_step: float,
    window_before: int = 10,
) -> np.ndarray:
    """Extract geometric fingerprint: vector of measure changes before emergence.

    Args:
        geometric_series: Dict mapping measure name -> values at each checkpoint.
        steps: Training step for each checkpoint index.
        emergence_step: Training step of capability emergence.
        window_before: Number of checkpoints before emergence to include.

    Returns:
        Feature vector: normalized change in each geometric measure over the window.
    """
    # Find checkpoint index closest to emergence step
    emergence_idx = np.argmin(np.abs(steps - emergence_step))
    start_idx = max(0, emergence_idx - window_before)

    features = []
    for measure_name, values in sorted(geometric_series.items()):
        if start_idx >= emergence_idx:
            features.extend([0.0, 0.0, 0.0])
            continue

        window = values[start_idx:emergence_idx + 1]
        if len(window) < 2:
            features.extend([0.0, 0.0, 0.0])
            continue

        # Feature 1: total change over window (direction + magnitude)
        total_change = float(window[-1] - window[0])

        # Feature 2: max absolute change between consecutive checkpoints
        diffs = np.diff(window)
        max_change = float(np.max(np.abs(diffs))) if len(diffs) > 0 else 0.0

        # Feature 3: variance of the derivative (how "noisy" the transition is)
        var_change = float(np.var(diffs)) if len(diffs) > 1 else 0.0

        features.extend([total_change, max_change, var_change])

    return np.array(features)


def build_fingerprint_matrix(
    geometric_series: dict[str, np.ndarray],
    steps: np.ndarray,
    emergence_events: list[dict],
    window_before: int = 10,
) -> tuple[np.ndarray, list[str]]:
    """Build matrix of geometric fingerprints for all emergence events.

    Args:
        geometric_series: Dict mapping measure name -> values array.
        steps: Training steps array.
        emergence_events: List of dicts with 'step' and 'capability'.
        window_before: Checkpoint window size.

    Returns:
        Tuple of (fingerprint_matrix, capability_labels).
    """
    fingerprints = []
    labels = []

    for event in emergence_events:
        if event.get("step") is None:
            continue

        fp = extract_geometric_fingerprint(
            geometric_series, steps, event["step"], window_before
        )
        fingerprints.append(fp)
        labels.append(event["capability"])

    return np.array(fingerprints), labels


def cluster_fingerprints(
    fingerprints: np.ndarray,
    labels: list[str],
    min_cluster_size: int = 3,
) -> dict:
    """Cluster geometric fingerprints and test alignment with capability type.

    Uses UMAP for visualization and HDBSCAN for clustering.
    Falls back to KMeans if HDBSCAN unavailable or finds no clusters.

    Returns:
        Dict with clustering results, ARI, MI, and UMAP coordinates.
    """
    if len(fingerprints) < 4:
        return {"error": "too few fingerprints for clustering", "n": len(fingerprints)}

    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(fingerprints)

    # Dimensionality reduction for visualization
    umap_coords = None
    try:
        from umap import UMAP
        reducer = UMAP(n_components=2, random_state=42, n_neighbors=min(5, len(X) - 1))
        umap_coords = reducer.fit_transform(X)
    except ImportError:
        # Fall back to PCA
        from sklearn.decomposition import PCA
        pca = PCA(n_components=min(2, X.shape[1]))
        umap_coords = pca.fit_transform(X)

    # Clustering
    cluster_labels = None
    try:
        from hdbscan import HDBSCAN
        clusterer = HDBSCAN(min_cluster_size=min_cluster_size)
        cluster_labels = clusterer.fit_predict(X)
    except ImportError:
        pass

    if cluster_labels is None or len(set(cluster_labels) - {-1}) < 2:
        # Fall back to KMeans with k = number of unique capabilities
        from sklearn.cluster import KMeans
        n_clusters = min(len(set(labels)), len(fingerprints) // 2)
        n_clusters = max(2, n_clusters)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X)

    # Convert capability labels to integer encoding
    unique_caps = sorted(set(labels))
    cap_to_int = {c: i for i, c in enumerate(unique_caps)}
    cap_int_labels = [cap_to_int[l] for l in labels]

    # Metrics
    ari = adjusted_rand_score(cap_int_labels, cluster_labels)
    nmi = normalized_mutual_info_score(cap_int_labels, cluster_labels)

    return {
        "adjusted_rand_index": float(ari),
        "normalized_mutual_info": float(nmi),
        "cluster_labels": cluster_labels.tolist(),
        "capability_labels": labels,
        "n_clusters": int(len(set(cluster_labels) - {-1})),
        "umap_coords": umap_coords.tolist() if umap_coords is not None else None,
    }


def classify_fingerprints(
    fingerprints: np.ndarray,
    labels: list[str],
) -> dict:
    """Train a simple classifier to predict capability type from fingerprint.

    Uses leave-one-out cross-validation with logistic regression.

    Returns:
        Dict with LOO accuracy and per-fold predictions.
    """
    if len(fingerprints) < 4:
        return {"error": "too few samples", "n": len(fingerprints)}

    unique_labels = sorted(set(labels))
    if len(unique_labels) < 2:
        return {"error": "need at least 2 capability types"}

    label_to_int = {l: i for i, l in enumerate(unique_labels)}
    y = np.array([label_to_int[l] for l in labels])

    scaler = StandardScaler()
    X = scaler.fit_transform(fingerprints)

    loo = LeaveOneOut()
    correct = 0
    predictions = []

    for train_idx, test_idx in loo.split(X):
        clf = LogisticRegression(max_iter=1000, random_state=42)
        try:
            clf.fit(X[train_idx], y[train_idx])
            pred = clf.predict(X[test_idx])[0]
        except Exception:
            pred = -1  # failed fold

        true = y[test_idx[0]]
        is_correct = pred == true
        if is_correct:
            correct += 1

        predictions.append({
            "true": labels[test_idx[0]],
            "predicted": unique_labels[pred] if pred >= 0 else "error",
            "correct": bool(is_correct),
        })

    n = len(fingerprints)
    chance = 1.0 / len(unique_labels)

    return {
        "loo_accuracy": correct / n,
        "chance_level": chance,
        "above_chance": (correct / n) > chance,
        "n_samples": n,
        "n_classes": len(unique_labels),
        "predictions": predictions,
    }
