from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Optional deps
try:
    from statsmodels.tsa.arima.model import ARIMA
    STATS_OK = True
except Exception:
    STATS_OK = False

try:
    from arch import arch_model
    ARCH_OK = True
except Exception:
    ARCH_OK = False


@dataclass
class VolCompareConfig:
    freq: str = "W-FRI"          # use weekly to keep runtime manageable
    horizon: int = 1             # 1-step ahead
    train_frac: float = 0.8
    window_weeks: int = 104      # rolling window for CAPM, GBM baseline
    refit_every: int = 8         # refit ARIMA/GARCH every N steps (weekly steps)


def _safe_series(x: pd.Series) -> pd.Series:
    s = pd.Series(x).dropna()
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def _weekly_return(log_returns: pd.DataFrame, freq: str) -> pd.DataFrame:
    # sum log returns over the week
    w = log_returns.resample(freq).sum(min_count=3)
    return w.dropna(how="all")


def _weekly_vol(log_returns: pd.DataFrame, freq: str) -> pd.DataFrame:
    # realized weekly vol: std of daily log returns within week
    w = log_returns.resample(freq).std()
    return w.dropna(how="all")


def compute_market_weekly_vol(log_returns: pd.DataFrame, freq: str = "W-FRI") -> pd.Series:
    wvol = _weekly_vol(log_returns, freq=freq)
    return wvol.mean(axis=1).dropna().rename("mkt_weekly_vol")


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.nanmean((y_true - y_pred) ** 2)
    return float(np.sqrt(m))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.nanmean(np.abs(y_true - y_pred)))


def _qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # QLIKE for volatility forecasts. Work on variance scale.
    eps = 1e-12
    vt = np.maximum(y_true ** 2, eps)
    vp = np.maximum(y_pred ** 2, eps)
    return float(np.nanmean(np.log(vp) + vt / vp))


def _align(y: pd.Series, f: pd.Series) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    a = pd.concat([y.rename("y"), f.rename("f")], axis=1).dropna()
    return a["y"].values, a["f"].values, a.index


def forecast_baseline_historical(vol: pd.Series, window: int = 52) -> pd.Series:
    v = _safe_series(vol)
    # use trailing mean as forecast
    return v.rolling(window, min_periods=max(10, window // 4)).mean().shift(1)


def forecast_arima(vol: pd.Series, train_end: pd.Timestamp, refit_every: int = 8) -> pd.Series:
    v = _safe_series(vol)
    out = pd.Series(index=v.index, dtype=float)

    if not STATS_OK:
        out[:] = np.nan
        return out

    # simple ARIMA(1,0,1) on vol
    idx = v.index
    train_mask = idx <= train_end
    train_idx = idx[train_mask]
    test_idx = idx[~train_mask]

    if len(train_idx) < 30:
        out[:] = np.nan
        return out

    last_refit = None
    model_fit = None

    for i, t in enumerate(test_idx):
        # refit periodically using all data up to t-1
        if (last_refit is None) or (i % refit_every == 0):
            hist = v.loc[:t].iloc[:-1].dropna()
            if len(hist) < 30:
                continue
            try:
                model_fit = ARIMA(hist, order=(1,0,1)).fit()
                last_refit = t
            except Exception:
                model_fit = None
        if model_fit is None:
            continue
        try:
            fc = model_fit.forecast(steps=1)
            out.loc[t] = float(fc.iloc[0])
        except Exception:
            pass
    return out


def forecast_garch(weekly_ret: pd.Series, train_end: pd.Timestamp, refit_every: int = 8) -> pd.Series:
    r = _safe_series(weekly_ret)
    out = pd.Series(index=r.index, dtype=float)

    if not ARCH_OK:
        out[:] = np.nan
        return out

    idx = r.index
    train_mask = idx <= train_end
    test_idx = idx[~train_mask]
    if train_mask.sum() < 60:
        out[:] = np.nan
        return out

    model_fit = None
    for i, t in enumerate(test_idx):
        if i % refit_every == 0:
            hist = r.loc[:t].iloc[:-1].dropna()
            if len(hist) < 60:
                continue
            try:
                # scale returns for numerical stability
                am = arch_model(hist * 100.0, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
                model_fit = am.fit(disp="off")
            except Exception:
                model_fit = None
        if model_fit is None:
            continue
        try:
            f = model_fit.forecast(horizon=1, reindex=False)
            # variance forecast is in scaled units (percent), convert back
            var = float(f.variance.values[-1, 0]) / (100.0 ** 2)
            out.loc[t] = float(np.sqrt(max(var, 0.0)))
        except Exception:
            pass
    return out


def forecast_gbm_constant_sigma(weekly_ret: pd.Series, window: int = 52) -> pd.Series:
    r = _safe_series(weekly_ret)
    # for GBM, sigma is the std of returns; use rolling std as forecast
    return r.rolling(window, min_periods=max(10, window // 4)).std().shift(1)


def forecast_monte_carlo_sigma(weekly_ret: pd.Series, window: int = 52, n_paths: int = 2000, seed: int = 7) -> pd.Series:
    # For 1-step vol, MC under GBM collapses to sigma estimate; keep light and deterministic
    # We'll compute sigma like GBM; keep placeholder for future multi-step distribution forecasts.
    return forecast_gbm_constant_sigma(weekly_ret, window=window)


def forecast_capm_vol(weekly_ret: pd.DataFrame, market_ret: pd.Series, window: int = 104) -> pd.DataFrame:
    # CAPM-based volatility decomposition per sector:
    # var_i = beta_i^2 * var_mkt + var_eps
    # forecast uses trailing estimates
    m = _safe_series(market_ret)
    R = weekly_ret.copy().dropna(how="all")
    R = R.loc[m.index.intersection(R.index)]
    out = pd.DataFrame(index=R.index, columns=R.columns, dtype=float)

    for t in R.index:
        hist_idx = R.index[R.index < t]
        if len(hist_idx) < max(30, window // 2):
            continue
        hist_idx = hist_idx[-window:]
        mt = m.loc[hist_idx].values
        var_m = np.var(mt)
        if var_m < 1e-12:
            continue
        X = np.column_stack([np.ones_like(mt), mt])
        for c in R.columns:
            y = R.loc[hist_idx, c].values
            if np.isnan(y).mean() > 0.3:
                continue
            # OLS beta
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            beta = float(b[1])
            resid = y - X @ b
            var_eps = float(np.var(resid))
            vol_hat = np.sqrt(max(beta**2 * var_m + var_eps, 0.0))
            out.loc[t, c] = vol_hat
    return out


def compare_volatility_models(
    log_returns: pd.DataFrame,
    cfg: VolCompareConfig = VolCompareConfig(),
) -> Dict[str, object]:
    """Compare volatility forecasting methods side-by-side (weekly, fast).

    Targets:
      - Market weekly realized volatility (cross-sectional mean of weekly sector vol)
      - Also sector-level CAPM implied vols (optional extra table)

    Returns dict containing:
      - forecasts_df (market vol forecasts)
      - errors_df (error metrics for each model)
      - recommendation (best model name by RMSE; ties broken by QLIKE then MAE)
      - availability (which optional libs are available)
    """
    lr = log_returns.dropna(how="all").copy()
    if lr.empty:
        return {"forecasts_df": pd.DataFrame(), "errors_df": pd.DataFrame(), "recommendation": None, "availability": {}}

    # Weekly series
    wret = _weekly_return(lr, freq=cfg.freq)
    wvol = _weekly_vol(lr, freq=cfg.freq)
    mkt_vol = wvol.mean(axis=1).dropna()
    mkt_ret = wret.mean(axis=1).dropna()

    if len(mkt_vol) < 80:
        return {"forecasts_df": pd.DataFrame(), "errors_df": pd.DataFrame(), "recommendation": None, "availability": {}}

    train_end = mkt_vol.index[int(cfg.train_frac * len(mkt_vol.index))]

    # Forecasts (market)
    fc_hist = forecast_baseline_historical(mkt_vol, window=52)
    fc_arima = forecast_arima(mkt_vol, train_end=train_end, refit_every=cfg.refit_every)
    fc_garch = forecast_garch(mkt_ret, train_end=train_end, refit_every=cfg.refit_every)
    fc_gbm = forecast_gbm_constant_sigma(mkt_ret, window=52)
    fc_mc = forecast_monte_carlo_sigma(mkt_ret, window=52)

    forecasts = pd.DataFrame({
        "RealizedVol": mkt_vol,
        "HistMean": fc_hist,
        "ARIMA": fc_arima,
        "GARCH": fc_garch,
        "GBM": fc_gbm,
        "MonteCarlo": fc_mc,
    }).dropna(subset=["RealizedVol"])

    # Evaluate on test only
    test = forecasts.loc[forecasts.index > train_end].copy()

    rows = []
    for col in ["HistMean", "ARIMA", "GARCH", "GBM", "MonteCarlo"]:
        y, f, _ = _align(test["RealizedVol"], test[col])
        if len(y) < 10:
            continue
        rows.append({
            "Model": col,
            "RMSE": _rmse(y, f),
            "MAE": _mae(y, f),
            "QLIKE": _qlike(y, f),
            "Obs(weeks)": int(len(y)),
        })
    errors = pd.DataFrame(rows).sort_values(["RMSE", "QLIKE", "MAE"], ascending=[True, True, True])

    rec = None
    if not errors.empty:
        rec = str(errors.iloc[0]["Model"])

    # CAPM sector implied vols (optional)
    capm_vols = forecast_capm_vol(wret, mkt_ret, window=cfg.window_weeks)

    availability = {"statsmodels": STATS_OK, "arch": ARCH_OK}
    return {
        "forecasts_df": forecasts,
        "errors_df": errors,
        "recommendation": rec,
        "availability": availability,
        "capm_vols_df": capm_vols,
        "train_end": train_end,
    }
