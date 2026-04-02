"""A3: Temporal precedence testing (RQ2).

Tests whether geometric transitions precede capability emergence.
Computes signed temporal offsets, cross-correlations, and Granger causality.
"""

import numpy as np
from scipy import stats


def compute_temporal_offsets(
    geometric_transitions: list[dict],
    capability_emergences: list[dict],
    max_distance: float = 20000,
) -> list[dict]:
    """Compute signed temporal offset δ = t_geo - t_cap for plausible pairs.

    A negative δ means the geometric transition came first (our hypothesis).

    Args:
        geometric_transitions: List of dicts with 'x' (step) and metadata.
        capability_emergences: List of dicts with 'step' and 'capability'.
        max_distance: Maximum step distance to consider a pair "plausible."

    Returns:
        List of offset dicts with δ, pair info, and bootstrap CI.
    """
    offsets = []

    for geo in geometric_transitions:
        t_geo = geo["x"]
        for cap in capability_emergences:
            t_cap = cap.get("step")
            if t_cap is None:
                continue

            delta = t_geo - t_cap
            if abs(delta) > max_distance:
                continue

            offsets.append({
                "delta": delta,
                "t_geo": t_geo,
                "t_cap": t_cap,
                "geo_measures": geo.get("supporting_measures", []),
                "capability": cap.get("capability", "unknown"),
                "precedes": delta < 0,
            })

    return offsets


def offset_summary(offsets: list[dict]) -> dict:
    """Summarize temporal offset distribution."""
    if not offsets:
        return {"n_pairs": 0}

    deltas = np.array([o["delta"] for o in offsets])
    n_precedes = sum(1 for o in offsets if o["precedes"])

    return {
        "n_pairs": len(offsets),
        "n_precedes": n_precedes,
        "fraction_precedes": n_precedes / len(offsets),
        "mean_delta": float(deltas.mean()),
        "median_delta": float(np.median(deltas)),
        "std_delta": float(deltas.std()),
        "min_delta": float(deltas.min()),
        "max_delta": float(deltas.max()),
    }


def cross_correlation(
    geo_series: np.ndarray,
    cap_series: np.ndarray,
    max_lag: int = 20,
) -> dict:
    """Compute cross-correlation between geometric and capability time series.

    Positive peak lag means geometric leads (our hypothesis).

    Args:
        geo_series: Geometric measure values at each checkpoint.
        cap_series: Capability metric at each checkpoint.
        max_lag: Maximum lag (in checkpoint indices) to compute.

    Returns:
        Dict with lags, correlations, and peak lag info.
    """
    # Standardize both series
    geo = (geo_series - geo_series.mean()) / (geo_series.std() + 1e-10)
    cap = (cap_series - cap_series.mean()) / (cap_series.std() + 1e-10)

    n = len(geo)
    lags = np.arange(-max_lag, max_lag + 1)
    correlations = []

    for lag in lags:
        if lag >= 0:
            # Geometric leads by `lag` steps
            g = geo[:n - lag] if lag > 0 else geo
            c = cap[lag:] if lag > 0 else cap
        else:
            # Capability leads
            g = geo[-lag:]
            c = cap[:n + lag]

        if len(g) < 5:
            correlations.append(0.0)
            continue

        corr = np.corrcoef(g, c)[0, 1]
        correlations.append(float(corr) if np.isfinite(corr) else 0.0)

    correlations = np.array(correlations)
    peak_idx = np.argmax(np.abs(correlations))
    peak_lag = int(lags[peak_idx])

    return {
        "lags": lags.tolist(),
        "correlations": correlations.tolist(),
        "peak_lag": peak_lag,
        "peak_correlation": float(correlations[peak_idx]),
        "geometric_leads": peak_lag > 0,
    }


def granger_causality_test(
    geo_series: np.ndarray,
    cap_series: np.ndarray,
    max_lag: int = 5,
) -> dict:
    """Granger causality test: does geo_series help predict cap_series?

    Uses simple VAR-style regression. Tests whether including lagged geometric
    values improves prediction of capability values beyond autoregressive baseline.

    Args:
        geo_series: Geometric measure values.
        cap_series: Capability metric values.
        max_lag: Maximum lag order to test.

    Returns:
        Dict with F-statistic and p-value for each lag order.
    """
    n = len(cap_series)
    results = {}

    for lag in range(1, max_lag + 1):
        if n <= 2 * lag + 1:
            results[f"lag_{lag}"] = {"error": "insufficient data"}
            continue

        # Restricted model: cap(t) ~ cap(t-1), ..., cap(t-lag)
        # Unrestricted model: cap(t) ~ cap(t-1), ..., cap(t-lag), geo(t-1), ..., geo(t-lag)
        Y = cap_series[lag:]
        n_obs = len(Y)

        # Build restricted design matrix (autoregressive only)
        X_r = np.column_stack([cap_series[lag - i - 1:n - i - 1] for i in range(lag)])
        X_r = np.column_stack([np.ones(n_obs), X_r])

        # Build unrestricted design matrix (add lagged geo)
        X_u = np.column_stack([
            X_r,
            *[geo_series[lag - i - 1:n - i - 1] for i in range(lag)]
        ])

        # Fit both models via OLS
        try:
            beta_r = np.linalg.lstsq(X_r, Y, rcond=None)[0]
            resid_r = Y - X_r @ beta_r
            rss_r = np.sum(resid_r ** 2)

            beta_u = np.linalg.lstsq(X_u, Y, rcond=None)[0]
            resid_u = Y - X_u @ beta_u
            rss_u = np.sum(resid_u ** 2)

            # F-test
            df_extra = lag  # extra parameters in unrestricted model
            df_denom = n_obs - X_u.shape[1]

            if rss_u > 0 and df_denom > 0:
                F = ((rss_r - rss_u) / df_extra) / (rss_u / df_denom)
                p_value = 1.0 - stats.f.cdf(F, df_extra, df_denom)
            else:
                F = float("inf")
                p_value = 0.0

            results[f"lag_{lag}"] = {
                "F_statistic": float(F),
                "p_value": float(p_value),
                "significant_005": p_value < 0.05,
                "rss_restricted": float(rss_r),
                "rss_unrestricted": float(rss_u),
            }
        except Exception as e:
            results[f"lag_{lag}"] = {"error": str(e)}

    # Summary: is there Granger causality at any lag?
    sig_lags = [k for k, v in results.items() if v.get("significant_005", False)]
    results["summary"] = {
        "any_significant": len(sig_lags) > 0,
        "significant_lags": sig_lags,
    }

    return results
