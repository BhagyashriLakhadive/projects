"""Canonical income-statement contract and accounting coherence."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Expenses are positive deductions; other income is signed. All values INR million.
DRIVERS = [
    "revenue", "cost_of_revenue", "cash_operating_expense",
    "depreciation_amortization", "interest_expense", "other_income_net",
    "tax_expense",
]
LINES = DRIVERS + ["gross_profit", "ebitda", "ebit", "profit_before_tax", "net_profit"]
KEY_LINES = ["revenue", "ebitda", "net_profit"]
NONNEGATIVE = [x for x in DRIVERS if x != "other_income_net"]


def reconcile(drivers: pd.DataFrame) -> pd.DataFrame:
    """Bottom-up coherent point forecasts; derived lines are not modeled twice."""
    result = drivers.loc[:, DRIVERS].astype(float).copy()
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Missing/nonfinite drivers cannot be treated as zero.")
    if (result[NONNEGATIVE] < 0).any().any():
        raise ValueError("Unexpected negative driver for this prototype's sign convention.")
    result["gross_profit"] = result.revenue - result.cost_of_revenue
    result["ebitda"] = result.gross_profit - result.cash_operating_expense
    result["ebit"] = result.ebitda - result.depreciation_amortization
    result["profit_before_tax"] = result.ebit - result.interest_expense + result.other_income_net
    result["net_profit"] = result.profit_before_tax - result.tax_expense
    return result[LINES]


def prepare_forecast(drivers: pd.DataFrame) -> pd.DataFrame:
    """Constrain nonnegative modeled drivers, retaining signed profits and other income."""
    out = drivers.loc[:, DRIVERS].copy()
    out[NONNEGATIVE] = out[NONNEGATIVE].clip(lower=0)
    return reconcile(out)


def coherence_error(frame: pd.DataFrame) -> float:
    return float(np.max(np.abs(frame[LINES].to_numpy() - reconcile(frame)[LINES].to_numpy())))


def scale_normalized_error(actual: pd.DataFrame, predicted: pd.DataFrame,
                           history: pd.DataFrame) -> float:
    """Equal-weight MAE over key financial lines; history-derived scale, with a floor."""
    scale = history[KEY_LINES].abs().mean().clip(lower=.02 * history.revenue.abs().mean())
    return float(((actual[KEY_LINES].to_numpy() - predicted[KEY_LINES].to_numpy()) /
                  scale.to_numpy()).__abs__().mean())


def line_metrics(actual: pd.DataFrame, predicted: pd.DataFrame, history: pd.DataFrame,
                 season: int = 4) -> pd.DataFrame:
    """RMSE/MAE in currency units; WAPE and seasonal MASE where defined."""
    rows = []
    for line in LINES:
        a = actual[line].to_numpy()
        p = predicted[line].to_numpy()
        error = a - p
        h = history[line].to_numpy()
        naive = np.mean(np.abs(h[season:] - h[:-season])) if len(h) > season else np.nan
        denom = np.abs(a).sum()
        rows.append({
            "line": line, "mae": np.mean(np.abs(error)),
            "rmse": np.sqrt(np.mean(error ** 2)),
            "wape_pct": 100 * np.abs(error).sum() / denom if denom > 1e-9 else np.nan,
            "mase": np.mean(np.abs(error)) / naive if naive > 1e-9 else np.nan,
            "bias": np.mean(p - a),
        })
    return pd.DataFrame(rows)
