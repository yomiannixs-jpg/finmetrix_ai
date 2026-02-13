from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
import pandas as pd

try:
    from scipy import stats
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1, power: int = 2) -> Tuple[float, float, int]:
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    mask = np.isfinite(e1) & np.isfinite(e2)
    e1 = e1[mask]; e2 = e2[mask]
    n = int(e1.size)
    if n < 10:
        return np.nan, np.nan, n
    if power == 1:
        d = np.abs(e1) - np.abs(e2)
    else:
        d = (e1**2) - (e2**2)
    d_mean = float(np.mean(d))
    lag = max(h - 1, 0)
    nw_lag = max(lag, int(round(n ** (1/3))))
    gamma0 = float(np.mean((d - d_mean) ** 2))
    var = gamma0
    for k in range(1, nw_lag + 1):
        cov = float(np.mean((d[k:] - d_mean) * (d[:-k] - d_mean)))
        w = 1.0 - (k / (nw_lag + 1.0))
        var += 2.0 * w * cov
    if var <= 1e-12:
        return np.nan, np.nan, n
    dm_stat = d_mean / np.sqrt(var / n)
    if _HAVE_SCIPY:
        p = float(2.0 * (1.0 - stats.t.cdf(np.abs(dm_stat), df=max(n - 1, 1))))
    else:
        # normal approx
        p = float(2.0 * (1.0 - 0.5 * (1.0 + np.math.erf(np.abs(dm_stat) / np.sqrt(2.0)))))
    return float(dm_stat), p, n

def dm_matrix(errors: Dict[str, np.ndarray], h: int = 1, power: int = 2) -> pd.DataFrame:
    models = list(errors.keys())
    mat = pd.DataFrame(index=models, columns=models, dtype=float)
    for i, m1 in enumerate(models):
        for j, m2 in enumerate(models):
            if i == j:
                mat.loc[m1, m2] = np.nan
            else:
                _, p, _ = diebold_mariano(errors[m1], errors[m2], h=h, power=power)
                mat.loc[m1, m2] = p
    return mat

def split_sample_rmse(realized: np.ndarray, forecasts: Dict[str, np.ndarray]) -> pd.DataFrame:
    y = np.asarray(realized, dtype=float)
    n = len(y)
    mid = n // 2
    rows = []
    for name, f in forecasts.items():
        f = np.asarray(f, dtype=float)
        m = np.isfinite(y) & np.isfinite(f)
        e_full = np.full(n, np.nan)
        e_full[m] = y[m] - f[m]
        e1 = e_full[:mid]; e2 = e_full[mid:]
        rmse1 = np.sqrt(np.nanmean(e1**2)) if np.isfinite(e1).sum() >= 5 else np.nan
        rmse2 = np.sqrt(np.nanmean(e2**2)) if np.isfinite(e2).sum() >= 5 else np.nan
        rows.append((name, float(rmse1), float(rmse2)))
    return pd.DataFrame(rows, columns=["Model", "RMSE_FirstHalf", "RMSE_SecondHalf"]).set_index("Model")

def block_bootstrap_rmse_ci(realized: np.ndarray, forecasts: Dict[str, np.ndarray], B: int = 200, block: int = 4, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = np.asarray(realized, dtype=float)
    rows = []
    for name, f in forecasts.items():
        f = np.asarray(f, dtype=float)
        m = np.isfinite(y) & np.isfinite(f)
        yv = y[m]; fv = f[m]
        nv = len(yv)
        if nv < 10:
            rows.append((name, np.nan, np.nan, np.nan))
            continue
        boots = []
        for _ in range(B):
            out_y = []
            out_f = []
            while len(out_y) < nv:
                start = rng.integers(0, max(nv - block + 1, 1))
                out_y.extend(yv[start:start+block].tolist())
                out_f.extend(fv[start:start+block].tolist())
            out_y = np.asarray(out_y[:nv], dtype=float)
            out_f = np.asarray(out_f[:nv], dtype=float)
            boots.append(float(np.sqrt(np.mean((out_y - out_f) ** 2))))
        boots = np.asarray(boots, dtype=float)
        rmse_hat = float(np.sqrt(np.mean((yv - fv) ** 2)))
        lo, hi = np.percentile(boots, [2.5, 97.5]).tolist()
        rows.append((name, rmse_hat, float(lo), float(hi)))
    return pd.DataFrame(rows, columns=["Model", "RMSE", "RMSE_CI_2.5", "RMSE_CI_97.5"]).set_index("Model")
