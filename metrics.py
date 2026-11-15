"""
metrics.py — FitResult dataclass and goodness-of-fit metric calculations.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


# ---------------------------------------------------------------------------
# FitResult: the central data structure
# ---------------------------------------------------------------------------

@dataclass
class FitResult:
    """
    All information produced by one (dataset, function) fitting attempt.

    Passed between fit_all.py, metrics.py, and plot_utils.py without
    any re-computation. Also serialised to CSV/JSON by fit_all.py.
    """
    # Identification
    dataset_id: int
    func_name: str

    # Fitted parameters
    params: Optional[np.ndarray]    # shape (k,)
    stderr: Optional[np.ndarray]    # shape (k,) — sqrt(diag(pcov))
    pcov:   Optional[np.ndarray]    # full (k×k) covariance matrix

    # Convergence metadata
    converged:          bool
    fallback_used:      bool        # True if differential_evolution was used
    n_restarts_tried:   int
    best_restart_index: int         # which restart gave the lowest SSE (-1 if N/A)

    # Dataset / model size
    n_points: int
    n_params: int

    # Goodness-of-fit metrics (all None if fit failed)
    sse:          Optional[float]
    rmse:         Optional[float]
    r2:           Optional[float]
    aic:          Optional[float]
    bic:          Optional[float]
    reduced_chi2: Optional[float]
    aicc:         Optional[float] = None   # AICc (small-sample corrected AIC)
    n_used:       Optional[int]   = None   # finite-prediction count (== n_points for a valid fit)
    resid_ms:     Optional[float] = None   # SSE/(n-k); same number as reduced_chi2

    # Raw arrays for plotting (stored here to avoid re-evaluation)
    x_data: Optional[np.ndarray] = None
    y_data: Optional[np.ndarray] = None   # transformed y (what was actually fitted)
    y_pred: Optional[np.ndarray] = None   # model prediction at x_data points

    # Error information if fit failed
    error_msg: Optional[str] = None


# ---------------------------------------------------------------------------
# Information criteria — ONE implementation for the whole project
# ---------------------------------------------------------------------------
# Likelihood.  Every unweighted fit in this project minimises SSE, i.e. it is
# the maximum-likelihood fit of a homoscedastic Gaussian regression whose
# residual variance sigma^2 is ESTIMATED (sigma_hat^2 = SSE/n).  That variance
# is a parameter of the likelihood, so the effective parameter count is
#     K = k + 1
# (Burnham & Anderson 2002 §2.2; Hurvich & Tsai 1989 for the small-sample
# form).  Until 5 Sep 2026 the project used K = k; the extra +2 in AIC cancels
# in every comparison but the small-sample correction 2K(K+1)/(n-K-1) does
# not, and it flipped 4 of 32 full-curve winners (review 2026-09-05, item 2).
# The old convention survives only as sensitivity_aicc_convention.py.
#
# chi^2-form criteria with a KNOWN sigma (sims/studies/study_common.py) do not
# estimate sigma^2 and therefore use K = k; that helper documents its own
# likelihood.
COUNT_VARIANCE_PARAM: bool = True


def effective_k(k: int, count_variance: Optional[bool] = None) -> int:
    """Number of estimated parameters of the Gaussian likelihood."""
    cv = COUNT_VARIANCE_PARAM if count_variance is None else count_variance
    return int(k) + (1 if cv else 0)


def information_criteria(sse: float, n: int, k: int,
                         count_variance: Optional[bool] = None) -> dict:
    """AIC, AICc, BIC of a least-squares fit from (SSE, n, k).

    AIC  = n ln(SSE/n) + 2K
    AICc = AIC + 2K(K+1)/(n-K-1)      nan when n <= K + 1
    BIC  = n ln(SSE/n) + K ln n
    with K = effective_k(k).  Additive constants of the log-likelihood are
    dropped, so only differences between models on the SAME data are
    meaningful.  SSE = 0 gives -inf for all three; SSE < 0, nan or n = 0
    gives nan.
    """
    K = effective_k(k, count_variance)
    if sse is None or not np.isfinite(sse) or n <= 0 or sse < 0:
        return dict(aic=np.nan, aicc=np.nan, bic=np.nan)
    if sse == 0.0:
        return dict(aic=-np.inf, aicc=-np.inf, bic=-np.inf)
    aic = float(n * np.log(sse / n) + 2.0 * K)
    bic = float(n * np.log(sse / n) + K * np.log(n))
    aicc = float(aic + 2.0 * K * (K + 1) / (n - K - 1)) if n > K + 1 else float("nan")
    return dict(aic=aic, aicc=aicc, bic=bic)


def aicc_from_sse(sse: float, n: int, k: int,
                  count_variance: Optional[bool] = None) -> float:
    """AICc alone (the quantity every selection in this project minimises)."""
    return information_criteria(sse, n, k, count_variance)["aicc"]


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, k: int,
                    allow_masked: bool = False) -> dict:
    """
    Compute all goodness-of-fit metrics for a single fit.

    Parameters
    ----------
    y_true : 1-D array of observed values (after any dataset-specific transform)
    y_pred : 1-D array of model predictions at the same x points
    k      : number of mean-function parameters (the variance is added inside)
    allow_masked : if False (default) a prediction that is non-finite at ANY
             point where y_true is finite makes the fit INVALID: every metric
             is nan and n_used reports how many points were finite.  This is
             the common-support rule the whole project relies on (a fit
             undefined at most x used to be scored on the survivors and win;
             review 2026-09-05 item 1).  Pass allow_masked=True only for a
             diagnostic that explicitly wants the partial-support score.

    Returns
    -------
    dict with keys: sse, rmse, r2, aic, aicc, bic, resid_ms, reduced_chi2
    (alias of resid_ms, the archive column name), n_used

    Formulas
    --------
    n    = len(y_true)
    SSE  = Σ (y_true - y_pred)²
    RMSE = √(SSE / n)
    R²   = 1 - SSE / SS_tot      where SS_tot = Σ(y_true - mean(y_true))²
           Note: R² can be negative when the model is worse than the mean line.
    AIC / AICc / BIC : information_criteria(SSE, n, k)   (K = k + 1)
    resid_ms = SSE / (n - k)     (residual mean square; nan when n ≤ k;
                                  stored as `reduced_chi2` — it is a
                                  chi-square only when residuals are in
                                  units of a known σ, which unweighted
                                  fits never are)

    Edge cases
    ----------
    SSE = 0          → R² = 1.0, AIC = AICc = BIC = -inf
    SS_tot = 0       → R² = nan (constant y_true)
    n ≤ k            → resid_ms = nan (degrees of freedom exhausted)
    masked and not allow_masked → all metrics nan, n_used = finite count
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    NAN = dict(sse=np.nan, rmse=np.nan, r2=np.nan,
               aic=np.nan, aicc=np.nan, bic=np.nan, reduced_chi2=np.nan)

    finite_true = np.isfinite(y_true)
    mask = finite_true & np.isfinite(y_pred)
    n_used = int(mask.sum())
    if n_used == 0:
        return dict(**NAN, n_used=0)
    if n_used < int(finite_true.sum()) and not allow_masked:
        return dict(**NAN, n_used=n_used)

    yt = y_true[mask]
    yp = y_pred[mask]
    n  = len(yt)

    residuals = yt - yp
    sse  = float(np.sum(residuals ** 2))
    rmse = float(np.sqrt(sse / n))

    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - sse / ss_tot) if ss_tot > 0 else float("nan")

    ic = information_criteria(sse, n, k)

    dof = n - k
    resid_ms = float(sse / dof) if dof > 0 else float("nan")

    # `reduced_chi2` is the archive's column name for the SAME number.  For
    # an unweighted fit it is the residual mean square SSE/(n-k) in y-units
    # squared — no error variance enters, so it is NOT a calibrated chi-square
    # and must not be read as one (review 2026-09-05b item 7).  The genuinely
    # weighted studies (sims/studies/study_common.py) compute their own
    # chi-square from replicate s.e.m.
    return dict(sse=sse, rmse=rmse, r2=r2, aic=ic["aic"], aicc=ic["aicc"],
                bic=ic["bic"], resid_ms=resid_ms, reduced_chi2=resid_ms,
                n_used=n_used)


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def best_by_r2(results: list[FitResult]) -> Optional[FitResult]:
    """Return the FitResult with the highest finite R² among converged fits."""
    valid = [r for r in results
             if r.converged and r.r2 is not None and np.isfinite(r.r2)]
    return max(valid, key=lambda r: r.r2) if valid else None


def best_by_aic(results: list[FitResult]) -> Optional[FitResult]:
    """Return the FitResult with the lowest finite AIC among converged fits."""
    valid = [r for r in results
             if r.converged and r.aic is not None and np.isfinite(r.aic)]
    return min(valid, key=lambda r: r.aic) if valid else None


def best_by_aicc(results: list[FitResult]) -> Optional[FitResult]:
    """Return the FitResult with the lowest finite AICc among converged fits."""
    valid = [r for r in results
             if r.converged and r.aicc is not None and np.isfinite(r.aicc)]
    return min(valid, key=lambda r: r.aicc) if valid else None


def summarize_dataset(results: list[FitResult]) -> dict:
    """
    Return a summary dict for one dataset.
    Keys: best_r2_func, best_r2_value, best_aic_func, best_aic_value,
          best_aicc_func, best_aicc_value.
    Values are None if no valid fits exist.
    """
    br2   = best_by_r2(results)
    baic  = best_by_aic(results)
    baicc = best_by_aicc(results)
    return {
        "best_r2_func":    br2.func_name   if br2   else None,
        "best_r2_value":   br2.r2          if br2   else None,
        "best_aic_func":   baic.func_name  if baic  else None,
        "best_aic_value":  baic.aic        if baic  else None,
        "best_aicc_func":  baicc.func_name if baicc else None,
        "best_aicc_value": baicc.aicc      if baicc else None,
    }


# ---------------------------------------------------------------------------
# Monte-Carlo permutation p-value
# ---------------------------------------------------------------------------

def perm_pvalue(null, observed, two_sided: bool = True) -> float:
    """(b + 1) / (B + 1) permutation p-value (Phipson & Smyth 2010).

    b = number of permuted statistics at least as extreme as the observed one
    (|.| for two-sided), B = number of finite draws.  Counting the observed
    statistic among the draws keeps the estimate valid for a finite B and
    bounds it below by 1/(B+1); a reported 0.000 was never a valid value
    (review 2026-09-05 item 8).
    """
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if null.size == 0 or observed is None or not np.isfinite(observed):
        return float("nan")
    if two_sided:
        b = int(np.sum(np.abs(null) >= abs(observed)))
    else:
        b = int(np.sum(null >= observed))
    return float((b + 1) / (null.size + 1))
