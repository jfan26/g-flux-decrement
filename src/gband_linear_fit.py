"""Utilities for measuring g-band decrement and redshift trends.

This module intentionally avoids third-party dependencies so it can run in
minimal environments and from notebooks without extra setup.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_EFFECTIVE_WAVELENGTH_A = {
    "g": 4770.0,
    "r": 6231.0,
    "i": 7625.0,
    "z": 9134.0,
}


@dataclass(frozen=True)
class ObjectPhotometry:
    """Single object with redshift and available griz magnitudes."""

    name: str
    redshift: float
    magnitudes: Dict[str, float]


@dataclass(frozen=True)
class LinearFit:
    """Simple ordinary least-squares fit y = intercept + slope * x."""

    intercept: float
    slope: float
    r: float
    r_squared: float

    def predict(self, x: float) -> float:
        return self.intercept + self.slope * x


@dataclass(frozen=True)
class FitProfile:
    """Per-object continuum fit and derived g-band decrement."""

    name: str
    redshift: float
    observed_g: float
    predicted_g: float
    delta_g: float
    continuum_bands: Sequence[str]
    continuum_fit: LinearFit


@dataclass(frozen=True)
class QuadraticFit:
    """Quadratic regression y = a + b*x + c*x^2."""

    a: float
    b: float
    c: float
    r_squared: float

    def predict(self, x: float) -> float:
        return self.a + self.b * x + self.c * (x**2)


@dataclass(frozen=True)
class ModelDiagnostics:
    """Common model quality metrics."""

    n: int
    num_params: int
    sse: float
    rmse: float
    mae: float
    r_squared: float
    adjusted_r_squared: float
    aic: float
    bic: float


@dataclass(frozen=True)
class SigmaClippedFitResult:
    """Final linear fit after iterative sigma clipping."""

    fit: LinearFit
    sigma: float
    iterations: int
    sigma_threshold: float
    included_profiles: Sequence[FitProfile]
    clipped_profiles: Sequence[FitProfile]


def _parse_float(value: str) -> Optional[float]:
    raw = (value or "").strip()
    if not raw or raw.lower() == "nan":
        return None
    return float(raw)


def load_griz_catalog(csv_path: str | Path) -> List[ObjectPhotometry]:
    """Load catalog rows into ObjectPhotometry records."""

    rows: List[ObjectPhotometry] = []
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            redshift = _parse_float(row.get("z_source", ""))
            if redshift is None:
                continue

            magnitudes: Dict[str, float] = {}
            for band in ("g", "r", "i", "z"):
                parsed = _parse_float(row.get(f"{band}_mag", ""))
                if parsed is not None:
                    magnitudes[band] = parsed

            rows.append(
                ObjectPhotometry(
                    name=(row.get("name") or "").strip() or "unknown",
                    redshift=redshift,
                    magnitudes=magnitudes,
                )
            )

    return rows


def fit_linear(xs: Iterable[float], ys: Iterable[float]) -> LinearFit:
    """Return OLS fit parameters and linear correlation."""

    x_values = list(xs)
    y_values = list(ys)
    if len(x_values) != len(y_values):
        raise ValueError("xs and ys must be the same length.")
    if len(x_values) < 2:
        raise ValueError("Need at least two points for a linear fit.")

    x_mean = sum(x_values) / len(x_values)
    y_mean = sum(y_values) / len(y_values)

    s_xx = sum((x - x_mean) ** 2 for x in x_values)
    s_yy = sum((y - y_mean) ** 2 for y in y_values)
    s_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_values, y_values))
    if s_xx == 0:
        raise ValueError("Cannot fit when all x values are identical.")

    slope = s_xy / s_xx
    intercept = y_mean - slope * x_mean

    if s_yy == 0:
        r = 0.0
        r_squared = 0.0
    else:
        denom = math.sqrt(s_xx * s_yy)
        r = s_xy / denom if denom else 0.0
        r_squared = r * r

    return LinearFit(intercept=intercept, slope=slope, r=r, r_squared=r_squared)


def _rank_with_ties(values: Sequence[float]) -> List[float]:
    """Return average ranks (1-based) for values with tie handling."""

    indexed = sorted((value, idx) for idx, value in enumerate(values))
    ranks = [0.0] * len(values)

    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][0] == indexed[i][0]:
            j += 1

        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            _, original_idx = indexed[k]
            ranks[original_idx] = avg_rank

        i = j + 1

    return ranks


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Pearson correlation coefficient."""

    if len(xs) != len(ys):
        raise ValueError("xs and ys must be the same length.")
    if len(xs) < 2:
        raise ValueError("Need at least two points for correlation.")

    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    s_xx = sum((x - x_mean) ** 2 for x in xs)
    s_yy = sum((y - y_mean) ** 2 for y in ys)
    s_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    denom = math.sqrt(s_xx * s_yy)
    return s_xy / denom if denom else 0.0


def spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient."""

    return pearson_correlation(_rank_with_ties(xs), _rank_with_ties(ys))


def _percentile(sorted_values: Sequence[float], percentile: float) -> float:
    """Linear-interpolated percentile for values already sorted ascending."""

    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sequence.")
    if percentile <= 0:
        return sorted_values[0]
    if percentile >= 100:
        return sorted_values[-1]

    position = (len(sorted_values) - 1) * percentile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])


def _gaussian_elimination_3x3(matrix: List[List[float]], vector: List[float]) -> Tuple[float, float, float]:
    """Solve a 3x3 linear system with Gaussian elimination."""

    m = [row[:] for row in matrix]
    v = vector[:]

    for pivot in range(3):
        max_row = max(range(pivot, 3), key=lambda idx: abs(m[idx][pivot]))
        if abs(m[max_row][pivot]) < 1e-12:
            raise ValueError("Matrix is singular; cannot solve system.")
        if max_row != pivot:
            m[pivot], m[max_row] = m[max_row], m[pivot]
            v[pivot], v[max_row] = v[max_row], v[pivot]

        pivot_value = m[pivot][pivot]
        for col in range(pivot, 3):
            m[pivot][col] /= pivot_value
        v[pivot] /= pivot_value

        for row in range(pivot + 1, 3):
            factor = m[row][pivot]
            for col in range(pivot, 3):
                m[row][col] -= factor * m[pivot][col]
            v[row] -= factor * v[pivot]

    x = [0.0, 0.0, 0.0]
    for row in range(2, -1, -1):
        x[row] = v[row] - sum(m[row][col] * x[col] for col in range(row + 1, 3))

    return x[0], x[1], x[2]


def fit_quadratic(xs: Sequence[float], ys: Sequence[float]) -> QuadraticFit:
    """Fit quadratic relation y = a + b*x + c*x^2 with OLS."""

    if len(xs) != len(ys):
        raise ValueError("xs and ys must be the same length.")
    if len(xs) < 3:
        raise ValueError("Need at least three points for a quadratic fit.")

    n = float(len(xs))
    sum_x = sum(xs)
    sum_x2 = sum(x * x for x in xs)
    sum_x3 = sum((x**3) for x in xs)
    sum_x4 = sum((x**4) for x in xs)
    sum_y = sum(ys)
    sum_xy = sum(x * y for x, y in zip(xs, ys))
    sum_x2y = sum((x * x) * y for x, y in zip(xs, ys))

    lhs = [
        [n, sum_x, sum_x2],
        [sum_x, sum_x2, sum_x3],
        [sum_x2, sum_x3, sum_x4],
    ]
    rhs = [sum_y, sum_xy, sum_x2y]

    a, b, c = _gaussian_elimination_3x3(lhs, rhs)
    predictions = [a + b * x + c * (x**2) for x in xs]
    diagnostics = compute_model_diagnostics(ys, predictions, num_params=3)

    return QuadraticFit(a=a, b=b, c=c, r_squared=diagnostics.r_squared)


def compute_model_diagnostics(
    y_true: Sequence[float], y_pred: Sequence[float], num_params: int
) -> ModelDiagnostics:
    """Compute fit quality statistics for model comparison."""

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be the same length.")
    if len(y_true) == 0:
        raise ValueError("Cannot compute diagnostics for empty data.")
    if num_params < 1:
        raise ValueError("num_params must be >= 1.")

    n = len(y_true)
    residuals = [truth - pred for truth, pred in zip(y_true, y_pred)]
    sse = sum(res * res for res in residuals)
    rmse = math.sqrt(sse / n)
    mae = sum(abs(res) for res in residuals) / n

    y_mean = sum(y_true) / n
    sst = sum((y - y_mean) ** 2 for y in y_true)
    r_squared = 1.0 - (sse / sst) if sst else 0.0

    if n > num_params:
        adjusted_r_squared = 1.0 - (1.0 - r_squared) * (n - 1) / (n - num_params)
    else:
        adjusted_r_squared = 0.0

    if sse > 0:
        aic = n * math.log(sse / n) + 2 * num_params
        bic = n * math.log(sse / n) + num_params * math.log(n)
    else:
        aic = float("-inf")
        bic = float("-inf")

    return ModelDiagnostics(
        n=n,
        num_params=num_params,
        sse=sse,
        rmse=rmse,
        mae=mae,
        r_squared=r_squared,
        adjusted_r_squared=adjusted_r_squared,
        aic=aic,
        bic=bic,
    )


def _sample_standard_deviation(values: Sequence[float]) -> float:
    """Return sample standard deviation for a sequence."""

    n = len(values)
    if n < 2:
        return 0.0

    avg = sum(values) / n
    variance = sum((value - avg) ** 2 for value in values) / (n - 1)
    return math.sqrt(variance)


def linear_fit_accuracy_summary(profiles: Sequence[FitProfile]) -> Dict[str, float]:
    """Summarize scatter-linked accuracy metrics for delta_g(z) linear fit."""

    if len(profiles) < 2:
        raise ValueError("Need at least two profiles for linear fit summary.")

    x_values = [profile.redshift for profile in profiles]
    y_values = [profile.delta_g for profile in profiles]
    fit = fit_linear(x_values, y_values)
    predictions = [fit.predict(x) for x in x_values]
    diagnostics = compute_model_diagnostics(y_values, predictions, num_params=2)
    residuals = [truth - pred for truth, pred in zip(y_values, predictions)]

    within_rmse = sum(abs(residual) <= diagnostics.rmse for residual in residuals) / len(residuals)
    within_2rmse = (
        sum(abs(residual) <= 2.0 * diagnostics.rmse for residual in residuals) / len(residuals)
    )

    y_range = max(y_values) - min(y_values) if len(y_values) > 1 else 0.0
    nrmse_by_range = diagnostics.rmse / y_range if y_range > 0 else 0.0

    return {
        "slope": fit.slope,
        "intercept": fit.intercept,
        "r": fit.r,
        "r_squared": diagnostics.r_squared,
        "adjusted_r_squared": diagnostics.adjusted_r_squared,
        "rmse": diagnostics.rmse,
        "mae": diagnostics.mae,
        "within_pm_rmse_fraction": within_rmse,
        "within_pm_2rmse_fraction": within_2rmse,
        "nrmse_by_delta_g_range": nrmse_by_range,
    }


def iterative_sigma_clipped_linear_fit(
    profiles: Sequence[FitProfile],
    sigma_threshold: float = 3.0,
    max_iterations: int = 10,
    min_points: int = 3,
) -> SigmaClippedFitResult:
    """Iteratively clip outliers in delta_g(z) and refit a linear relation."""

    if len(profiles) < min_points:
        raise ValueError(f"Need at least {min_points} profiles for sigma clipping.")
    if sigma_threshold <= 0:
        raise ValueError("sigma_threshold must be > 0.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1.")
    if min_points < 2:
        raise ValueError("min_points must be >= 2.")

    active_indices = list(range(len(profiles)))
    iterations_run = 0

    for iteration in range(1, max_iterations + 1):
        iterations_run = iteration
        active_profiles = [profiles[idx] for idx in active_indices]
        fit = fit_delta_g_vs_redshift(active_profiles)
        residuals = [profile.delta_g - fit.predict(profile.redshift) for profile in active_profiles]
        sigma = _sample_standard_deviation(residuals)

        if sigma == 0:
            break

        threshold = sigma_threshold * sigma
        kept_indices = [
            idx
            for idx, residual in zip(active_indices, residuals)
            if abs(residual) <= threshold
        ]

        if len(kept_indices) < min_points:
            break
        if len(kept_indices) == len(active_indices):
            break

        active_indices = kept_indices

    included_profiles = tuple(profiles[idx] for idx in active_indices)
    fit = fit_delta_g_vs_redshift(included_profiles)
    final_residuals = [profile.delta_g - fit.predict(profile.redshift) for profile in included_profiles]
    sigma = _sample_standard_deviation(final_residuals)

    active_set = set(active_indices)
    clipped_profiles = tuple(profile for idx, profile in enumerate(profiles) if idx not in active_set)

    return SigmaClippedFitResult(
        fit=fit,
        sigma=sigma,
        iterations=iterations_run,
        sigma_threshold=sigma_threshold,
        included_profiles=included_profiles,
        clipped_profiles=clipped_profiles,
    )


def normal_distribution_accuracy_summary(
    profiles: Sequence[FitProfile], fit: Optional[LinearFit] = None
) -> Dict[str, float]:
    """Summarize fit residuals using sigma under a normality assumption."""

    if len(profiles) < 2:
        raise ValueError("Need at least two profiles for fit summary.")

    x_values = [profile.redshift for profile in profiles]
    y_values = [profile.delta_g for profile in profiles]
    if fit is None:
        fit = fit_linear(x_values, y_values)

    predictions = [fit.predict(x) for x in x_values]
    residuals = [truth - pred for truth, pred in zip(y_values, predictions)]
    diagnostics = compute_model_diagnostics(y_values, predictions, num_params=2)
    sigma = _sample_standard_deviation(residuals)

    if sigma > 0:
        within_1sigma = sum(abs(residual) <= sigma for residual in residuals) / len(residuals)
        within_2sigma = sum(abs(residual) <= 2.0 * sigma for residual in residuals) / len(residuals)
    else:
        within_1sigma = 1.0
        within_2sigma = 1.0

    return {
        "slope": fit.slope,
        "intercept": fit.intercept,
        "r": fit.r,
        "r_squared": diagnostics.r_squared,
        "adjusted_r_squared": diagnostics.adjusted_r_squared,
        "sigma": sigma,
        "mae": diagnostics.mae,
        "mean_residual": sum(residuals) / len(residuals),
        "within_pm_1sigma_fraction": within_1sigma,
        "within_pm_2sigma_fraction": within_2sigma,
        "expected_pm_1sigma_fraction": 0.6827,
        "expected_pm_2sigma_fraction": 0.9545,
    }


def sources_outside_sigma_range(
    profiles: Sequence[FitProfile],
    fit: LinearFit,
    sigma: float,
    sigma_multiplier: float = 1.0,
) -> List[Dict[str, float | str]]:
    """Return sources with residuals outside ±(sigma_multiplier * sigma)."""

    if sigma < 0:
        raise ValueError("sigma must be >= 0.")
    if sigma_multiplier <= 0:
        raise ValueError("sigma_multiplier must be > 0.")

    threshold = sigma_multiplier * sigma
    rows: List[Dict[str, float | str]] = []

    for profile in profiles:
        predicted_delta = fit.predict(profile.redshift)
        residual = profile.delta_g - predicted_delta
        if abs(residual) <= threshold:
            continue

        if sigma > 0:
            sigma_units = residual / sigma
        else:
            sigma_units = math.copysign(float("inf"), residual)

        rows.append(
            {
                "name": profile.name,
                "z_source": profile.redshift,
                "delta_g": profile.delta_g,
                "predicted_delta_g": predicted_delta,
                "residual": residual,
                "sigma_units": sigma_units,
            }
        )

    rows.sort(key=lambda row: abs(float(row["residual"])), reverse=True)
    return rows


def build_fit_profile(
    obj: ObjectPhotometry,
    continuum_bands: Sequence[str] = ("r", "i", "z"),
    target_band: str = "g",
    effective_wavelength_a: Dict[str, float] = DEFAULT_EFFECTIVE_WAVELENGTH_A,
    min_continuum_points: int = 2,
) -> Optional[FitProfile]:
    """Create one fit profile for a single object, or None if not enough data."""

    observed_target = obj.magnitudes.get(target_band)
    if observed_target is None:
        return None

    used_bands: List[str] = [
        band for band in continuum_bands if band in obj.magnitudes and band in effective_wavelength_a
    ]
    if len(used_bands) < min_continuum_points:
        return None

    x_values = [math.log10(effective_wavelength_a[band]) for band in used_bands]
    y_values = [obj.magnitudes[band] for band in used_bands]
    continuum_fit = fit_linear(x_values, y_values)

    target_x = math.log10(effective_wavelength_a[target_band])
    predicted_target = continuum_fit.predict(target_x)
    delta_target = observed_target - predicted_target

    return FitProfile(
        name=obj.name,
        redshift=obj.redshift,
        observed_g=observed_target,
        predicted_g=predicted_target,
        delta_g=delta_target,
        continuum_bands=tuple(used_bands),
        continuum_fit=continuum_fit,
    )


def build_fit_profiles(
    objects: Sequence[ObjectPhotometry],
    continuum_bands: Sequence[str] = ("r", "i", "z"),
    target_band: str = "g",
    effective_wavelength_a: Dict[str, float] = DEFAULT_EFFECTIVE_WAVELENGTH_A,
    min_continuum_points: int = 2,
) -> List[FitProfile]:
    """Build all available per-object fit profiles."""

    profiles: List[FitProfile] = []
    for obj in objects:
        profile = build_fit_profile(
            obj=obj,
            continuum_bands=continuum_bands,
            target_band=target_band,
            effective_wavelength_a=effective_wavelength_a,
            min_continuum_points=min_continuum_points,
        )
        if profile is not None:
            profiles.append(profile)
    return profiles


def fit_delta_g_vs_redshift(profiles: Sequence[FitProfile]) -> LinearFit:
    """Fit global linear relation: delta_g = intercept + slope * redshift."""

    if len(profiles) < 2:
        raise ValueError("Need at least two fit profiles for redshift relation.")
    return fit_linear(
        xs=[profile.redshift for profile in profiles],
        ys=[profile.delta_g for profile in profiles],
    )


def bootstrap_linear_relation(
    profiles: Sequence[FitProfile],
    n_bootstrap: int = 2000,
    ci_percent: float = 95.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Bootstrap confidence intervals for slope/intercept/r of delta_g vs z."""

    if len(profiles) < 2:
        raise ValueError("Need at least two profiles for bootstrap analysis.")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap should be >= 100 for stable intervals.")
    if ci_percent <= 0 or ci_percent >= 100:
        raise ValueError("ci_percent must be in (0, 100).")

    rng = random.Random(seed)
    zs = [profile.redshift for profile in profiles]
    deltas = [profile.delta_g for profile in profiles]
    n = len(profiles)

    slopes: List[float] = []
    intercepts: List[float] = []
    correlations: List[float] = []
    r_squared_values: List[float] = []

    for _ in range(n_bootstrap):
        idxs = [rng.randrange(n) for _ in range(n)]
        sampled_z = [zs[idx] for idx in idxs]
        sampled_d = [deltas[idx] for idx in idxs]
        fit = fit_linear(sampled_z, sampled_d)
        slopes.append(fit.slope)
        intercepts.append(fit.intercept)
        correlations.append(fit.r)
        r_squared_values.append(fit.r_squared)

    slopes.sort()
    intercepts.sort()
    correlations.sort()
    r_squared_values.sort()

    alpha = (100.0 - ci_percent) / 2.0
    lower = alpha
    upper = 100.0 - alpha

    return {
        "slope_ci_low": _percentile(slopes, lower),
        "slope_ci_high": _percentile(slopes, upper),
        "intercept_ci_low": _percentile(intercepts, lower),
        "intercept_ci_high": _percentile(intercepts, upper),
        "pearson_r_ci_low": _percentile(correlations, lower),
        "pearson_r_ci_high": _percentile(correlations, upper),
        "r_squared_ci_low": _percentile(r_squared_values, lower),
        "r_squared_ci_high": _percentile(r_squared_values, upper),
    }


def permutation_test_linear_slope(
    profiles: Sequence[FitProfile], n_permutations: int = 5000, seed: int = 7
) -> float:
    """Two-sided permutation p-value for non-zero linear slope."""

    if len(profiles) < 3:
        raise ValueError("Need at least three profiles for permutation test.")
    if n_permutations < 100:
        raise ValueError("n_permutations should be >= 100 for stable p-values.")

    rng = random.Random(seed)
    zs = [profile.redshift for profile in profiles]
    deltas = [profile.delta_g for profile in profiles]

    observed = abs(fit_linear(zs, deltas).slope)
    count = 0

    shuffled = deltas[:]
    for _ in range(n_permutations):
        rng.shuffle(shuffled)
        slope = abs(fit_linear(zs, shuffled).slope)
        if slope >= observed:
            count += 1

    return (count + 1) / (n_permutations + 1)


def compare_linear_and_quadratic_models(
    profiles: Sequence[FitProfile],
) -> Dict[str, Dict[str, float]]:
    """Compare linear and quadratic models for delta_g(z)."""

    if len(profiles) < 3:
        raise ValueError("Need at least three profiles for model comparison.")

    z_values = [profile.redshift for profile in profiles]
    delta_values = [profile.delta_g for profile in profiles]

    linear_fit = fit_linear(z_values, delta_values)
    linear_pred = [linear_fit.predict(z) for z in z_values]
    linear_diag = compute_model_diagnostics(delta_values, linear_pred, num_params=2)

    quadratic_fit = fit_quadratic(z_values, delta_values)
    quadratic_pred = [quadratic_fit.predict(z) for z in z_values]
    quadratic_diag = compute_model_diagnostics(delta_values, quadratic_pred, num_params=3)

    preferred_by_bic = "quadratic" if quadratic_diag.bic < linear_diag.bic else "linear"
    preferred_by_aic = "quadratic" if quadratic_diag.aic < linear_diag.aic else "linear"

    return {
        "linear": {
            "intercept": linear_fit.intercept,
            "slope": linear_fit.slope,
            "r_squared": linear_diag.r_squared,
            "adjusted_r_squared": linear_diag.adjusted_r_squared,
            "rmse": linear_diag.rmse,
            "mae": linear_diag.mae,
            "aic": linear_diag.aic,
            "bic": linear_diag.bic,
        },
        "quadratic": {
            "a": quadratic_fit.a,
            "b": quadratic_fit.b,
            "c": quadratic_fit.c,
            "r_squared": quadratic_diag.r_squared,
            "adjusted_r_squared": quadratic_diag.adjusted_r_squared,
            "rmse": quadratic_diag.rmse,
            "mae": quadratic_diag.mae,
            "aic": quadratic_diag.aic,
            "bic": quadratic_diag.bic,
        },
        "model_preference": {
            "aic": preferred_by_aic,
            "bic": preferred_by_bic,
            "delta_aic_quadratic_minus_linear": quadratic_diag.aic - linear_diag.aic,
            "delta_bic_quadratic_minus_linear": quadratic_diag.bic - linear_diag.bic,
        },
    }


def to_table_rows(profiles: Sequence[FitProfile]) -> List[Dict[str, float | str]]:
    """Convert profiles to notebook-friendly row dicts."""

    return [
        {
            "name": profile.name,
            "z_source": profile.redshift,
            "g_obs": profile.observed_g,
            "g_pred": profile.predicted_g,
            "delta_g": profile.delta_g,
            "n_continuum_bands": len(profile.continuum_bands),
        }
        for profile in profiles
    ]
