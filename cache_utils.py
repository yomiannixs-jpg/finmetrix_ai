from __future__ import annotations

import hashlib
from typing import Any, Dict

import pandas as pd
import streamlit as st


def file_hash(uploaded_file) -> str:
    b = uploaded_file.getvalue()
    return hashlib.sha256(b).hexdigest()


@st.cache_data(show_spinner=False)
def cached_load_prices(file_bytes: bytes, file_name: str, outdir: str) -> pd.DataFrame:
    import os
    import engine

    class _UF:
        def __init__(self, b: bytes, n: str):
            self._b = b
            self.name = n
        def getvalue(self) -> bytes:
            return self._b

    os.makedirs(outdir, exist_ok=True)
    uf = _UF(file_bytes, file_name)
    return engine.load_any_price_file(uf, outdir=outdir)


@st.cache_data(show_spinner=False)
def cached_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    import engine
    return engine.to_log_returns(prices)


@st.cache_data(show_spinner=False)
def cached_vol_model_compare(log_returns: pd.DataFrame, cfg_dict: Dict[str, Any]):
    from econometrics_models import VolCompareConfig, compare_volatility_models
    cfg = VolCompareConfig(**cfg_dict)
    return compare_volatility_models(log_returns, cfg=cfg)
