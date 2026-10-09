"""Stage 5 (partial) — Probability distributions over corner difference.

Both functions return (diffs, probs) over a fixed support of -15..+15
so outputs are directly comparable and can be fed straight into evaluate.py.

Why -15..+15?
  The empirical 99.9th-percentile of |corner_diff| in the training data
  is well within 15. Truncating here loses < 0.1% of probability mass.
  We renormalise after truncation so probabilities always sum to 1.
"""

import numpy as np
from scipy.stats import nbinom, norm as _norm, poisson

# Fixed support shared by all distribution functions.
# Stored as int16 to keep memory small; functions return a copy.
DIFF_SUPPORT: np.ndarray = np.arange(-15, 16, dtype=np.int16)  # 31 values

# Seed for the copula's correlated-normal draws — fixed so repeated calls
# with the same (mu_h, mu_a, alpha, rho) are reproducible.
_RNG_SEED = 42


def diff_dist_independent(
    mu_h: float,
    mu_a: float,
    kmax: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Corner-difference distribution under the independence assumption.

    Models HC ~ Poisson(mu_h) and AC ~ Poisson(mu_a) as independent.
    The joint P(HC=i, AC=j) = p_h[i] * p_a[j] is computed via outer
    product.  Summing along diagonals (constant i−j = d) gives P(diff=d).

    numpy.trace(M, offset=k) sums M[i, i+k].  To get sum over i−j = d
    we need j = i−d, i.e. the column offset is −d:
        trace(joint, offset=−d) → sum of P(HC=i) * P(AC=i−d) = P(diff=d)

    Probabilities are renormalised to the [-15,+15] support after
    truncation at ±kmax.  The mass lost to truncation is typically <0.01%.

    This function deliberately ignores the negative HC/AC correlation
    (r ≈ −0.24).  Use diff_dist_copula to correct for it.
    """
    if mu_h <= 0 or mu_a <= 0:
        raise ValueError(f"Rates must be positive; got mu_h={mu_h}, mu_a={mu_a}")

    counts = np.arange(kmax + 1)
    p_h = poisson.pmf(counts, mu_h)   # P(HC = i) for i = 0..kmax
    p_a = poisson.pmf(counts, mu_a)   # P(AC = j) for j = 0..kmax
    joint = np.outer(p_h, p_a)        # shape (kmax+1, kmax+1)

    # For diff d: trace(joint, offset=−d) sums joint[i, i−d]
    # which is P(HC=i) * P(AC=i−d), i.e. all (i,j) pairs with i−j=d.
    # Using a vectorised form avoids a Python loop over DIFF_SUPPORT.
    probs = np.array([np.trace(joint, offset=-int(d)) for d in DIFF_SUPPORT],
                     dtype=np.float64)

    total = probs.sum()
    if total <= 0:
        raise ValueError(
            f"Zero probability mass after truncation: mu_h={mu_h}, mu_a={mu_a}"
        )
    probs /= total

    return DIFF_SUPPORT.astype(np.int16).copy(), probs


def diff_dist_independent_batch(
    mu_h_arr: np.ndarray,
    mu_a_arr: np.ndarray,
    kmax: int = 20,
) -> np.ndarray:
    """Vectorised version of diff_dist_independent for arrays of rates.

    Returns probs of shape (N, 31) — one probability distribution per row.
    Avoids per-match Python loops by computing all outer products at once
    via broadcasting: joint[n, i, j] = p_h[n, i] * p_a[n, j].

    Diagonal sums are extracted with one np.einsum call per diff value
    (31 total, a fixed cost independent of N) rather than per match —
    each call still operates on the full batch of N matches at once.
    """
    N = len(mu_h_arr)
    counts = np.arange(kmax + 1)                    # (K,)
    p_h = poisson.pmf(counts[None, :], mu_h_arr[:, None])  # (N, K)
    p_a = poisson.pmf(counts[None, :], mu_a_arr[:, None])  # (N, K)

    # joint[n, i, j] = p_h[n, i] * p_a[n, j]  — shape (N, K, K)
    joint = p_h[:, :, None] * p_a[:, None, :]

    # Diagonal sums: for diff d we want sum_i joint[n, i, i-d]
    # Equivalent to: for each d, shift p_a by d positions and dot with p_h.
    # We use np.einsum over shifted p_a arrays.
    K = kmax + 1
    n_diffs = len(DIFF_SUPPORT)
    probs = np.zeros((N, n_diffs), dtype=np.float64)

    for k, d in enumerate(DIFF_SUPPORT):
        d = int(d)
        if d >= 0:
            # i - j = d  →  j = i - d  →  valid for i = d..K-1
            probs[:, k] = np.einsum("ni,ni->n", p_h[:, d:], p_a[:, :K-d])
        else:
            # i - j = d < 0  →  j = i - d = i + |d|  →  valid for i = 0..K-1+d
            probs[:, k] = np.einsum("ni,ni->n", p_h[:, :K+d], p_a[:, -d:])

    # Renormalise
    totals = probs.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0)
    probs /= totals

    return probs


# ── Stage 5: residual correlation and Gaussian copula ────────────────────

def estimate_rho(
    fitted_h: np.ndarray,
    fitted_a: np.ndarray,
    actual_h: np.ndarray,
    actual_a: np.ndarray,
) -> float:
    """Pearson residual correlation between within-match HC and AC residuals.

    Pearson residuals scale by sqrt(mu), which is the natural variance
    function for Poisson/NB models.  Using model-fitted mu (not raw
    marginals) ensures rho measures conditional correlation — what the
    marginal models fail to capture — rather than any confounding from
    league or form effects.

    Clipping mu to ≥1e-6 prevents divide-by-zero on extreme predictions.
    """
    mu_h = np.maximum(fitted_h, 1e-6)
    mu_a = np.maximum(fitted_a, 1e-6)
    res_h = (actual_h - mu_h) / np.sqrt(mu_h)
    res_a = (actual_a - mu_a) / np.sqrt(mu_a)
    return float(np.corrcoef(res_h, res_a)[0, 1])


def _nb2_cdf_grid(mu_arr: np.ndarray, alpha: float, max_count: int) -> np.ndarray:
    """NB2 CDF for a vector of means and counts 0..max_count.

    NB2 parameterisation: r = 1/alpha, p = 1/(1 + alpha*mu).
    Returns array of shape (N, max_count+1) where entry [n,k] = P(Y ≤ k | mu_arr[n]).
    """
    r = 1.0 / alpha
    p = 1.0 / (1.0 + alpha * mu_arr)           # (N,)
    k = np.arange(max_count + 1)               # (max_count+1,)
    return nbinom.cdf(k[None, :], r, p[:, None])  # (N, max_count+1)


def diff_dist_copula(
    mu_h: float,
    mu_a: float,
    alpha: float,
    rho: float,
    n_sim: int = 20_000,
    alpha_a: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Corner-difference distribution via Gaussian copula over NB2 marginals.

    HC ~ NB2(mu_h, alpha) and AC ~ NB2(mu_a, alpha_a) with joint dependence
    induced by a Gaussian copula with correlation rho.

    `alpha_a` defaults to `alpha`, i.e. one dispersion shared by both
    marginals, which is the original behaviour. Pass it explicitly to give the
    away marginal its own dispersion -- NegBinGLM estimates alpha_h and
    alpha_a separately and they differ by ~19%, so averaging them (as the
    caller used to) discards something the model already knows. See
    `src/tail_diagnostics.py`: alpha_a rises steeply with the predicted gap
    (corr +0.95) while alpha_h falls, so the average is worst exactly where
    the two diverge most -- high-gap fixtures, which is where diff >= +5
    outcomes concentrate.

    Algorithm (simulation):
      1. Draw z ~ BVN(0, [[1, rho], [rho, 1]]) — correlated standard normals.
      2. Transform to uniform: u = Phi(z).
      3. Apply NB2 PPF (via NB2 CDF + searchsorted) to get (HC_sim, AC_sim).
      4. Histogram differences onto DIFF_SUPPORT.

    NB2 parameterisation: Var(y) = mu + alpha * mu^2.  alpha → 0 recovers
    Poisson.  The searchsorted PPF is exact (no floating-point PPF inversion).

    alpha : NB2 dispersion for the HC marginal (and AC too, unless alpha_a).
    rho   : Pearson residual correlation (from estimate_rho on training data).
    """
    alpha_a = alpha if alpha_a is None else alpha_a

    rng = np.random.default_rng(_RNG_SEED)
    z = rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], n_sim)
    u1 = _norm.cdf(z[:, 0])
    u2 = _norm.cdf(z[:, 1])

    max_k = max(60, int((mu_h + mu_a) * 5))
    cdf_h = _nb2_cdf_grid(np.array([mu_h]), alpha, max_k)[0]   # (max_k+1,)
    cdf_a = _nb2_cdf_grid(np.array([mu_a]), alpha_a, max_k)[0]

    hc_sim = np.searchsorted(cdf_h, u1, side="left").clip(0, max_k)
    ac_sim = np.searchsorted(cdf_a, u2, side="left").clip(0, max_k)
    diff_sim = hc_sim.astype(np.int32) - ac_sim.astype(np.int32)

    support_min = int(DIFF_SUPPORT[0])
    support_max = int(DIFF_SUPPORT[-1])
    diff_clipped = np.clip(diff_sim, support_min, support_max)
    probs = (
        np.bincount(diff_clipped - support_min, minlength=len(DIFF_SUPPORT)).astype(float)
        / n_sim
    )
    total = probs.sum()
    probs /= total if total > 0 else 1.0

    return DIFF_SUPPORT.astype(np.int16).copy(), probs


def diff_dist_copula_batch(
    mu_h_arr: np.ndarray,
    mu_a_arr: np.ndarray,
    alpha: float,
    rho: float,
    n_sim: int = 20_000,
    _chunk: int = 300,
    alpha_a: float | None = None,
) -> np.ndarray:
    """Gaussian copula evaluation across N matches, chunked for memory.

    Returns probs of shape (N, 31).

    The same n_sim correlated latent draws are reused for every match
    (only the NB marginal differs per match), which gives a consistent
    variance reduction.  The NB PPF is computed via precomputed CDF +
    searchsorted — exact and ~10× faster than scipy.nbinom.ppf on large arrays.
    Matches are processed in chunks of `_chunk` to bound memory (the
    per-chunk simulation array is n_sim x chunk); within a chunk the CDF
    grid is built for all matches at once, but the searchsorted PPF and
    histogramming still loop match-by-match — not embarrassingly
    vectorised, just batched.

    alpha : NB2 dispersion for the HC marginal (and AC too, unless alpha_a).
    rho   : Pearson residual correlation.
    _chunk: matches processed per iteration (tune for memory vs speed).
    alpha_a: optional separate dispersion for the AC marginal; defaults to
        `alpha`. See `diff_dist_copula` for why this matters.
    """
    alpha_a = alpha if alpha_a is None else alpha_a

    N = len(mu_h_arr)
    n_diffs = len(DIFF_SUPPORT)
    support_min = int(DIFF_SUPPORT[0])
    support_max = int(DIFF_SUPPORT[-1])

    # Draw correlated latents once — shared across all matches
    rng = np.random.default_rng(_RNG_SEED)
    z = rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], n_sim)
    u1 = _norm.cdf(z[:, 0])   # (n_sim,)
    u2 = _norm.cdf(z[:, 1])   # (n_sim,)

    max_k = max(60, int(np.percentile(mu_h_arr + mu_a_arr, 99) * 5))
    probs = np.zeros((N, n_diffs), dtype=np.float64)

    for start in range(0, N, _chunk):
        end = min(start + _chunk, N)
        chunk = end - start

        # CDF grids: (chunk, max_k+1)
        cdf_h = _nb2_cdf_grid(mu_h_arr[start:end], alpha, max_k)
        cdf_a = _nb2_cdf_grid(mu_a_arr[start:end], alpha_a, max_k)

        # PPF via searchsorted: for each match, find smallest k with CDF(k) >= u
        hc_sim = np.empty((n_sim, chunk), dtype=np.int32)
        ac_sim = np.empty((n_sim, chunk), dtype=np.int32)
        for n in range(chunk):
            hc_sim[:, n] = np.searchsorted(cdf_h[n], u1, side="left").clip(0, max_k)
            ac_sim[:, n] = np.searchsorted(cdf_a[n], u2, side="left").clip(0, max_k)

        diff_sim = hc_sim - ac_sim                                         # (n_sim, chunk)
        diff_clipped = np.clip(diff_sim, support_min, support_max)
        diff_shifted = (diff_clipped - support_min).astype(np.int32)

        for n in range(chunk):
            probs[start + n] = (
                np.bincount(diff_shifted[:, n], minlength=n_diffs) / n_sim
            )

    # Renormalise (should already sum to 1, but guard against rounding)
    row_sums = probs.sum(axis=1, keepdims=True)
    probs /= np.where(row_sums > 0, row_sums, 1.0)
    return probs

