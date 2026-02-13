# NGX Pro Terminal


## Pro Terminal features
- NGX Optimizer: upload multi-sheet XLSX or any CSV/XLSX (wide/long), run LSTM regime classifier (TensorFlow) or rule-based fallback.
- Market Terminal: Twelve Data OHLCV via Time Series endpoint (set TWELVEDATA_API_KEY).
- Strategy Lab: common research analytics.


- Market Terminal includes SMA/EMA, RSI, MACD panels computed locally from OHLCV.


## Interpretations
The optimizer generates:
- `outputs/plain_english_interpretation_simple.txt`
- `outputs/plain_english_interpretation_thesis.txt`

It also saves `outputs/sector_summary_stats.csv`.


## PDF Export
The thesis-ready interpretation is also exported as a PDF automatically.


## Performance
- Uses Streamlit caching for file parsing, returns, and model comparison.
- Volatility model comparison defaults to weekly aggregation for stability on Render.
- 'Show full tables' is optional; leave it off for best performance.
