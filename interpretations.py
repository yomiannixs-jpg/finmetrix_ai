from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _safe_float(x) -> Optional[float]:
    try:
        if x is None:
            return None
        if hasattr(x, "item"):
            x = x.item()
        x = float(x)
        if np.isnan(x) or np.isinf(x):
            return None
        return x
    except Exception:
        return None


def _fmt_pct(x: Optional[float], nd: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x * 100:.{nd}f}%"


def _fmt(x: Optional[float], nd: int = 3) -> str:
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def annualize_return_from_log(log_r: np.ndarray, freq: int = 252) -> Optional[float]:
    x = np.asarray(log_r, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return None
    return float(np.exp(np.mean(x) * freq) - 1.0)


def annualize_vol_from_log(log_r: np.ndarray, freq: int = 252) -> Optional[float]:
    x = np.asarray(log_r, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return None
    return float(np.std(x) * np.sqrt(freq))


def sharpe_from_log(log_r: np.ndarray, freq: int = 252, rf: float = 0.0) -> Optional[float]:
    x = np.asarray(log_r, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return None
    ex = x - rf / freq
    sd = np.std(ex)
    if sd < 1e-12:
        return None
    return float(np.mean(ex) / sd * np.sqrt(freq))


def equity_from_log(log_r: pd.Series) -> pd.Series:
    r = pd.Series(log_r).fillna(0.0)
    return np.exp(r.cumsum())


def max_drawdown_from_log(log_r: pd.Series) -> Optional[float]:
    v = equity_from_log(log_r)
    peak = v.cummax()
    dd = v / peak - 1.0
    if dd.empty:
        return None
    return float(dd.min())


def sector_level_summary(log_returns: pd.DataFrame, freq: int = 252) -> pd.DataFrame:
    rows: List[Dict] = []
    for c in log_returns.columns:
        ser = log_returns[c].dropna()
        x = ser.values
        rows.append({
            "Sector": str(c),
            "Obs(Days)": int(ser.shape[0]),
            "Ann.Return": annualize_return_from_log(x, freq=freq),
            "Ann.Vol": annualize_vol_from_log(x, freq=freq),
            "Sharpe": sharpe_from_log(x, freq=freq),
            "MaxDD": max_drawdown_from_log(ser),
        })
    df = pd.DataFrame(rows)
    for col in ["Ann.Return", "Ann.Vol", "Sharpe", "MaxDD"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("Sharpe", ascending=False)


def _top_bottom(df: pd.DataFrame, col: str, k: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty or col not in df.columns:
        return df.head(0), df.head(0)
    t = df.dropna(subset=[col]).sort_values(col, ascending=False)
    top = t.head(k)
    bottom = t.tail(k).sort_values(col, ascending=True)
    return top, bottom


def _base_stats(prices: pd.DataFrame, port_log: pd.Series, thr_low: float, thr_high: float, reg_metrics: Dict, freq: int) -> Dict[str, Optional[float]]:
    r = pd.Series(port_log).dropna()
    ar = annualize_return_from_log(r.values, freq=freq)
    av = annualize_vol_from_log(r.values, freq=freq)
    sr = sharpe_from_log(r.values, freq=freq)
    mdd = max_drawdown_from_log(r)

    acc = None
    f1 = None
    note = None
    if isinstance(reg_metrics, dict):
        note = reg_metrics.get("note")
        acc = reg_metrics.get("accuracy")
        f1 = reg_metrics.get("macro_f1")

    return {
        "start": prices.index.min().date() if not prices.empty else None,
        "end": prices.index.max().date() if not prices.empty else None,
        "n_series": int(prices.shape[1]) if hasattr(prices, "shape") else None,
        "thr_low": thr_low,
        "thr_high": thr_high,
        "ann_return": ar,
        "ann_vol": av,
        "sharpe": sr,
        "maxdd": mdd,
        "acc": acc,
        "f1": f1,
        "note": note,
    }


def build_plain_english_simple(
    prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    port_log: pd.Series,
    weights_df: pd.DataFrame,
    applied_regime: pd.Series,
    reg_metrics: Dict,
    thr_low: float,
    thr_high: float,
    freq: int = 252,
) -> str:
    s = _base_stats(prices, port_log, thr_low, thr_high, reg_metrics, freq)
    lines: List[str] = []
    lines.append("PLAIN-ENGLISH INTERPRETATION (SIMPLE)")
    lines.append("=" * 78)
    lines.append("")
    lines.append("What you uploaded")
    lines.append(f"- Dates: {s['start']} to {s['end']}")
    lines.append(f"- Number of series: {s['n_series']}")
    lines.append("")
    lines.append("What the model does")
    lines.append("- Converts prices to daily log returns.")
    lines.append("- Labels each week as Low / Medium / High volatility.")
    lines.append(f"- Thresholds: Low/Medium={s['thr_low']:.6f}, Medium/High={s['thr_high']:.6f}")
    if s["note"]:
        lines.append(f"- Regime method: {s['note']}")
    elif s["acc"] is not None and s["f1"] is not None:
        lines.append(f"- LSTM check: accuracy={s['acc']:.3f}, macro-F1={s['f1']:.3f}")
    lines.append("")
    lines.append("What the strategy does")
    lines.append("- Low: Mean–Variance (seeks return with controlled risk).")
    lines.append("- Medium: Risk Parity (spreads risk across series).")
    lines.append("- High: Minimum Variance (more defensive).")
    lines.append("")
    lines.append("Performance summary")
    lines.append(f"- Annual return: {_fmt_pct(s['ann_return'])}")
    lines.append(f"- Annual volatility: {_fmt_pct(s['ann_vol'])}")
    lines.append(f"- Sharpe: {_fmt(s['sharpe'], 2)}")
    lines.append(f"- Max drawdown: {_fmt_pct(s['maxdd'])}")
    lines.append("")
    lines.append("How to read the charts")
    lines.append("- Equity curve: up = profit, down = loss.")
    lines.append("- Drawdown: how far it fell from the last peak.")
    lines.append("- Rolling Sharpe: higher = better risk-adjusted periods.")
    lines.append("- Weights heatmap: brighter = bigger weight; fast changes = more trading.")
    lines.append("- Applied regime: when the market was calm vs volatile.")
    lines.append("")
    lines.append("Sector-by-sector (standalone)")
    sec = sector_level_summary(log_returns, freq=freq)
    top, bottom = _top_bottom(sec, "Sharpe", k=5)
    lines.append("Top 5 by Sharpe:")
    if top.empty:
        lines.append("- —")
    else:
        for _, row in top.iterrows():
            lines.append(f"- {row['Sector']} (Sharpe={_fmt(_safe_float(row['Sharpe']),2)})")
    lines.append("Bottom 5 by Sharpe:")
    if bottom.empty:
        lines.append("- —")
    else:
        for _, row in bottom.iterrows():
            lines.append(f"- {row['Sector']} (Sharpe={_fmt(_safe_float(row['Sharpe']),2)})")
    lines.append("")
    return "\n".join(lines)


def build_plain_english_thesis(
    prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    port_log: pd.Series,
    weights_df: pd.DataFrame,
    applied_regime: pd.Series,
    reg_metrics: Dict,
    thr_low: float,
    thr_high: float,
    freq: int = 252,
) -> str:
    s = _base_stats(prices, port_log, thr_low, thr_high, reg_metrics, freq)
    lines: List[str] = []
    lines.append("PLAIN-ENGLISH INTERPRETATION (THESIS-READY)")
    lines.append("=" * 78)
    lines.append("")
    lines.append("A. Data and preprocessing")
    lines.append(f"The application ingests sector/index price series spanning {s['start']} to {s['end']} across {s['n_series']} series.")
    lines.append("Prices are transformed into daily log returns, r_t = ln(P_t/P_{t-1}), ensuring consistent compounding and additive aggregation over time.")
    lines.append("")
    lines.append("B. Volatility regimes")
    lines.append("Weekly market volatility is proxied by the cross-sectional mean of rolling 21-day sector volatilities.")
    lines.append(f"Training-based quantile thresholds define regimes: Low/Medium={s['thr_low']:.6f}, Medium/High={s['thr_high']:.6f}.")
    if s["note"]:
        lines.append(f"Regime assignment uses: {s['note']}.")
    elif s["acc"] is not None and s["f1"] is not None:
        lines.append(f"LSTM diagnostics (held-out split): accuracy={s['acc']:.3f}, macro-F1={s['f1']:.3f}.")
    lines.append("Economically, the High regime represents elevated uncertainty in sector returns, motivating a defensive allocation rule.")
    lines.append("")
    lines.append("C. Regime-conditioned allocation rule")
    lines.append("The portfolio rebalances weekly (W-FRI) using a rolling window to estimate means and covariances.")
    lines.append("Low regimes: constrained mean–variance (long-only, capped weights). Medium regimes: risk parity (balanced risk contributions). High regimes: minimum variance (capital preservation), with covariance shrinkage.")
    lines.append("")
    lines.append("D. Interpretation of charts and tables")
    lines.append("Equity curve: exp(cumulative log returns) is the portfolio value index. Drawdown captures peak-to-trough losses and recovery dynamics. Rolling Sharpe summarizes time-varying risk-adjusted performance.")
    lines.append("Weights heatmap and applied regime provide diagnostics on concentration, turnover, and the state sequence driving the policy switch.")
    lines.append("")
    lines.append("E. Summary performance")
    lines.append(f"Annualized return is {_fmt_pct(s['ann_return'])} with annualized volatility {_fmt_pct(s['ann_vol'])}, implying a Sharpe ratio of {_fmt(s['sharpe'],2)}.")
    lines.append(f"Maximum drawdown is {_fmt_pct(s['maxdd'])}, representing the worst realized peak-to-trough decline over the sample.")
    lines.append("")
    lines.append("F. Sector-by-sector interpretation (standalone)")
    sec = sector_level_summary(log_returns, freq=freq)
    top, bottom = _top_bottom(sec, "Sharpe", k=5)
    lines.append("Top sectors by Sharpe (best risk-adjusted standalone performance):")
    if top.empty:
        lines.append("- —")
    else:
        for _, row in top.iterrows():
            lines.append(
                f"- {row['Sector']}: Sharpe={_fmt(_safe_float(row['Sharpe']),2)}, "
                f"Ann.Return={_fmt_pct(_safe_float(row['Ann.Return']))}, "
                f"Ann.Vol={_fmt_pct(_safe_float(row['Ann.Vol']))}, "
                f"MaxDD={_fmt_pct(_safe_float(row['MaxDD']))}"
            )
    lines.append("Bottom sectors by Sharpe (weakest risk-adjusted):")
    if bottom.empty:
        lines.append("- —")
    else:
        for _, row in bottom.iterrows():
            lines.append(
                f"- {row['Sector']}: Sharpe={_fmt(_safe_float(row['Sharpe']),2)}, "
                f"Ann.Return={_fmt_pct(_safe_float(row['Ann.Return']))}, "
                f"Ann.Vol={_fmt_pct(_safe_float(row['Ann.Vol']))}, "
                f"MaxDD={_fmt_pct(_safe_float(row['MaxDD']))}"
            )
    lines.append("")
    lines.append("G. Practical limitations")
    lines.append("If TensorFlow/LSTM is unavailable, the app defaults to rule-based regimes; portfolio differences arise only when the resulting regime path differs.")
    lines.append("Covariance estimates are sample-dependent; shrinkage reduces noise but does not eliminate model risk. Transaction costs are approximated from turnover and should be sensitivity-tested.")
    lines.append("")
    return "\n".join(lines)


def write_dual_plain_english_reports(
    outdir: str,
    prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    port_log: pd.Series,
    weights_df: pd.DataFrame,
    applied_regime: pd.Series,
    reg_metrics: Dict,
    thr_low: float,
    thr_high: float,
    freq: int = 252,
) -> Tuple[str, str]:
    os.makedirs(outdir, exist_ok=True)

    simple = build_plain_english_simple(
        prices=prices,
        log_returns=log_returns,
        port_log=port_log,
        weights_df=weights_df,
        applied_regime=applied_regime,
        reg_metrics=reg_metrics or {},
        thr_low=thr_low,
        thr_high=thr_high,
        freq=freq,
    )
    thesis = build_plain_english_thesis(
        prices=prices,
        log_returns=log_returns,
        port_log=port_log,
        weights_df=weights_df,
        applied_regime=applied_regime,
        reg_metrics=reg_metrics or {},
        thr_low=thr_low,
        thr_high=thr_high,
        freq=freq,
    )

    p1 = os.path.join(outdir, "plain_english_interpretation_simple.txt")
    p2 = os.path.join(outdir, "plain_english_interpretation_thesis.txt")

    with open(p1, "w", encoding="utf-8") as f:
        f.write(simple)
    with open(p2, "w", encoding="utf-8") as f:
        f.write(thesis)

    # also write sector summary CSV
    try:
        sector_level_summary(log_returns, freq=freq).to_csv(os.path.join(outdir, "sector_summary_stats.csv"), index=False)
    except Exception:
        pass

    return p1, p2


# -----------------------------
# PDF EXPORT (THESIS VERSION)
# -----------------------------
def export_thesis_pdf(outdir: str, thesis_txt_path: str):
    try:
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib import colors
        from reportlab.lib.units import inch
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfbase import pdfmetrics

        pdf_path = thesis_txt_path.replace(".txt", ".pdf")
        doc = SimpleDocTemplate(pdf_path)
        styles = getSampleStyleSheet()
        story = []

        with open(thesis_txt_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:
            story.append(Paragraph(line.strip(), styles["Normal"]))
            story.append(Spacer(1, 0.2 * inch))

        doc.build(story)
        return pdf_path
    except Exception:
        return None

# -----------------------------
# FULL PROFESSIONAL PDF REPORT
# -----------------------------
def export_full_professional_report_pdf(
    outdir: str,
    title: str = "NGX AI Portfolio Optimisation Report",
    subtitle: str = "Regime-Conditioned Strategy, Diagnostics, and Sector-by-Sector Interpretation",
    author: str = "",
    include_images: bool = True,
):
    """Create ONE thesis-ready PDF with cover, executive summary, key tables, and key charts.

    The function looks for standard outputs in `outdir` (csv/png/txt) and embeds whatever exists.
    Returns: path to created PDF, or None on failure.
    """
    try:
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
        )
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.units import inch
        from reportlab.lib import colors
        import datetime

        styles = getSampleStyleSheet()
        H1 = ParagraphStyle("H1", parent=styles["Heading1"], spaceAfter=12)
        H2 = ParagraphStyle("H2", parent=styles["Heading2"], spaceAfter=8)
        BODY = ParagraphStyle("BODY", parent=styles["BodyText"], leading=14, spaceAfter=6)
        SMALL = ParagraphStyle("SMALL", parent=styles["BodyText"], fontSize=9, leading=11, textColor=colors.grey, spaceAfter=6)

        pdf_path = os.path.join(outdir, "NGX_AI_Full_Professional_Report.pdf")
        doc = SimpleDocTemplate(pdf_path, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
        story = []

        # Cover
        story.append(Paragraph(title, H1))
        story.append(Paragraph(subtitle, BODY))
        story.append(Spacer(1, 0.25 * inch))
        meta = f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        if author.strip():
            meta = f"Author: {author}<br/>{meta}"
        story.append(Paragraph(meta, SMALL))
        story.append(PageBreak())

        # Helper to read files
        def _read_text(fn: str) -> str:
            p = os.path.join(outdir, fn)
            if not os.path.exists(p):
                return ""
            with open(p, "r", encoding="utf-8") as f:
                return f.read().strip()

        def _read_csv(fn: str) -> Optional[pd.DataFrame]:
            p = os.path.join(outdir, fn)
            if not os.path.exists(p):
                return None
            try:
                return pd.read_csv(p)
            except Exception:
                return None

        def _add_table(df: pd.DataFrame, max_rows: int = 20, title: Optional[str] = None):
            if df is None or df.empty:
                return
            if title:
                story.append(Paragraph(title, H2))
            d = df.copy()
            if len(d) > max_rows:
                d = d.head(max_rows)
                story.append(Paragraph(f"(Showing first {max_rows} rows)", SMALL))
            # Convert to string for display
            d = d.fillna("")
            data = [list(d.columns)] + d.astype(str).values.tolist()
            tbl = Table(data, repeatRows=1, hAlign="LEFT")
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1f2a44")),
                ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTSIZE", (0,0), (-1,0), 9),
                ("GRID", (0,0), (-1,-1), 0.25, colors.lightgrey),
                ("FONTSIZE", (0,1), (-1,-1), 8),
                ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.whitesmoke, colors.lightgrey]),
                ("VALIGN", (0,0), (-1,-1), "TOP"),
                ("LEFTPADDING", (0,0), (-1,-1), 4),
                ("RIGHTPADDING", (0,0), (-1,-1), 4),
                ("TOPPADDING", (0,0), (-1,-1), 3),
                ("BOTTOMPADDING", (0,0), (-1,-1), 3),
            ]))
            story.append(tbl)
            story.append(Spacer(1, 0.2 * inch))

        def _add_image(fn: str, caption: str):
            p = os.path.join(outdir, fn)
            if not (include_images and os.path.exists(p)):
                return
            story.append(Paragraph(caption, BODY))
            img = Image(p)
            img._restrictSize(6.5 * inch, 4.0 * inch)
            story.append(img)
            story.append(Spacer(1, 0.2 * inch))

        # Executive summary (from thesis interpretation if present)
        story.append(Paragraph("1. Executive summary", H2))
        thesis_txt = _read_text("plain_english_interpretation_thesis.txt")
        if not thesis_txt:
            thesis_txt = _read_text("plain_english_interpretation_simple.txt")
        if thesis_txt:
            # Only first ~40 lines for executive summary
            lines = thesis_txt.splitlines()
            snippet = "\n".join(lines[:40]).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            for para in snippet.split("\n\n"):
                story.append(Paragraph(para.replace("\n", "<br/>"), BODY))
        else:
            story.append(Paragraph("No interpretation text was found in outputs/. Run optimisation to generate it.", BODY))
        story.append(PageBreak())

        # Key performance tables
        story.append(Paragraph("2. Key performance tables", H2))
        _add_table(_read_csv("summary_stats_regime_conditioned.csv"), title="2.1 Summary statistics (strategy)")
        _add_table(_read_csv("performance_by_regime.csv"), title="2.2 Performance by predicted regime")
        _add_table(_read_csv("sector_summary_stats.csv"), title="2.3 Sector standalone summary (sorted by Sharpe)")
        _add_table(_read_csv("vol_model_errors.csv"), title="2.4 Volatility model comparison (forecast accuracy)")
        _add_table(_read_csv("vol_model_forecasts_weekly.csv"), max_rows=15, title="2.5 Volatility forecasts (sample)")


        # Plots
        story.append(PageBreak())
        story.append(Paragraph("3. Charts and diagnostics", H2))
        _add_image("cumulative_returns.png", "3.1 Equity curve (cumulative performance)")
        _add_image("drawdown.png", "3.2 Drawdown (peak-to-trough losses)")
        _add_image("rolling_sharpe.png", "3.3 Rolling Sharpe (time-varying risk-adjusted performance)")
        _add_image("applied_regime_over_time.png", "3.4 Applied regime over time (weekly)")
        _add_image("weights_heatmap_regime_conditioned.png", "3.5 Weights heatmap (allocation over time)")
        _add_image("vol_forecasts_plot.png", "3.6 Volatility forecasts vs realized (weekly)")


        # Append full interpretations
        story.append(PageBreak())
        story.append(Paragraph("4. Full plain-English interpretations", H2))
        simple_txt = _read_text("plain_english_interpretation_simple.txt")
        thesis_txt_full = _read_text("plain_english_interpretation_thesis.txt")
        if simple_txt:
            story.append(Paragraph("4.1 Simple (undergraduate) interpretation", H2))
            for block in simple_txt.split("\n\n"):
                story.append(Paragraph(block.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>"), BODY))
        if thesis_txt_full:
            story.append(Paragraph("4.2 Thesis-ready interpretation", H2))
            for block in thesis_txt_full.split("\n\n"):
                story.append(Paragraph(block.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>"), BODY))

        doc.build(story)
        return pdf_path
    except Exception:
        return None
