"""JSON ingestion with a strict point-in-time and period-grain contract."""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from .financials import DRIVERS, NONNEGATIVE, reconcile


def normalize_filings(company: dict[str, Any], as_of: str | pd.Timestamp) -> tuple[pd.DataFrame, list[dict]]:
    """Keep non-cumulative, complete filings available by as_of; retain latest revision.

    The independent prototype accepts calendar quarters/years, INR million only.
    Real ingestion requires currency/scale mapping and company-specific fiscal calendars.
    """
    cutoff = pd.Timestamp(as_of)
    issues = []
    rows = []
    if company.get("currency") != "INR" or company.get("unit") != "million":
        raise ValueError("Currency/unit unsupported; normalize explicitly before ingestion.")
    for filing in company.get("filings", []):
        key = {"company_id": company["company_id"], "period_end": filing.get("period_end")}
        try:
            start = pd.Timestamp(filing["period_start"])
            end = pd.Timestamp(filing["period_end"])
            filed = pd.Timestamp(filing["filed_at"])
            frequency = filing["frequency"]
            if filed > cutoff:
                issues.append({**key, "reason": "not_available_at_cutoff"})
                continue
            if filed < end or start > end or frequency not in {"quarterly", "annual"}:
                raise ValueError("invalid dates or frequency")
            if filing.get("is_cumulative", False):
                raise ValueError("cumulative YTD must be converted upstream")
            period = end.to_period("Q-DEC" if frequency == "quarterly" else "Y-DEC")
            if start != period.start_time.normalize() or end != period.end_time.normalize():
                raise ValueError("nonstandard calendar period")
            values = {name: float(filing["metrics"][name]) for name in DRIVERS}
            if not np.isfinite(list(values.values())).all() or any(values[k] < 0 for k in NONNEGATIVE):
                raise ValueError("invalid metric or sign")
            rows.append({"period_end": end, "frequency": frequency, "filed_at": filed,
                         "revision": int(filing.get("revision", 0)), **values})
        except (ValueError, TypeError, KeyError) as exc:
            issues.append({**key, "reason": f"quarantined: {exc}"})
    fields = ["period_end", "frequency", "filed_at", "revision"] + DRIVERS
    if not rows:
        return pd.DataFrame(columns=fields), issues
    df = pd.DataFrame(rows).sort_values(["filed_at", "revision"])
    duplicate_count = int(df.duplicated(["period_end", "frequency"]).sum())
    if duplicate_count:
        issues.append({"company_id": company["company_id"], "reason": "superseded_versions", "count": duplicate_count})
    df = df.drop_duplicates(["period_end", "frequency"], keep="last").sort_values("period_end")
    return df.reset_index(drop=True), issues


def annualize(normalized: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Aggregate actual complete quarters, not estimated quarters. Prefer filed annual totals."""
    rows = []
    issues = []
    if normalized.empty:
        return pd.DataFrame(columns=DRIVERS, index=pd.Index([], name="year")), issues
    df = normalized.assign(year=normalized.period_end.dt.year,
                           quarter=normalized.period_end.dt.quarter)
    for year, group in df.groupby("year"):
        annual = group[group.frequency == "annual"]
        quarterly = group[group.frequency == "quarterly"]
        q_complete = len(quarterly) == 4 and set(quarterly.quarter) == {1,2,3,4}
        if len(annual):
            row = annual.iloc[-1][DRIVERS].astype(float)
            if q_complete and not np.allclose(row.to_numpy(), quarterly[DRIVERS].sum().to_numpy(), rtol=.01, atol=.01):
                issues.append({"year": int(year), "reason": "annual_quarterly_disagreement_review"})
        elif q_complete:
            row = quarterly[DRIVERS].sum()
        else:
            issues.append({"year": int(year), "reason": "incomplete_quarters_not_annualized"})
            continue
        rows.append({"year": int(year), **row.to_dict()})
    if not rows:
        return pd.DataFrame(columns=DRIVERS, index=pd.Index([], name="year")), issues
    return reconcile(pd.DataFrame(rows).set_index("year").sort_index()), issues


def quarterly_history(normalized: pd.DataFrame) -> pd.DataFrame:
    df = normalized[normalized.frequency == "quarterly"].copy()
    if df.empty:
        return pd.DataFrame(columns=DRIVERS)
    df = df.set_index(df.period_end.dt.to_period("Q-DEC")).sort_index()
    if not df.index.equals(pd.period_range(df.index.min(), df.index.max(), freq="Q-DEC")):
        raise ValueError("Quarterly history has gaps; use annual/pooled route or review.")
    return reconcile(df[DRIVERS])
