"""Deterministic fictional datasets. No company identities or original financial records."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .financials import DRIVERS, reconcile

INDUSTRIES = ["Manufacturing", "Technology", "Retail", "Services", "Healthcare"]
INDUSTRY_COST = np.array([.57, .31, .71, .40, .48])
INDUSTRY_OPEX = np.array([.23, .44, .20, .38, .32])
INDUSTRY_GROWTH = np.array([.045, .105, .052, .076, .065])
PRODUCTIVITY = np.array([1.2, 2.0, 1.05, 1.5, 1.7])


def make_filing(period, values, freq, revision=0, delay=None):
    start = period.start_time.normalize()
    end = period.end_time.normalize()
    available = end + pd.Timedelta(days=delay if delay is not None else (35 if freq == "quarterly" else 75))
    return {
        "period_start": str(start.date()), "period_end": str(end.date()),
        "frequency": freq, "filed_at": str(available.date()), "revision": revision,
        "is_cumulative": False, "metrics": {k: round(float(values[k]), 6) for k in DRIVERS},
    }


def build_listed(seed=42):
    """Nine anonymous fictional listed firms with 84–100 quarterly observations."""
    rng = np.random.default_rng(seed)
    companies = []
    for i in range(9):
        n = [84, 88, 92, 96, 100, 84, 92, 96, 100][i]
        periods = pd.period_range(end="2024Q4", periods=n, freq="Q-DEC")
        industry = i % 5
        g = INDUSTRY_GROWTH[industry] / 4
        revenue = np.empty(n)
        revenue[0] = rng.uniform(90, 400)
        shocks = rng.normal(0, .025, n)
        for t in range(1, n):
            morph = .45 * shocks[t-1] if i % 3 == 0 else 0
            revenue[t] = revenue[t-1] * np.exp(g + shocks[t] + morph)
        if i % 3 != 1:
            revenue *= 1 + .09 * np.sin(2*np.pi*(np.arange(n)+i)/4)
        cost_ratio = np.empty(n); op_ratio = np.empty(n)
        cost_ratio[0] = INDUSTRY_COST[industry]
        op_ratio[0] = INDUSTRY_OPEX[industry]
        for t in range(1, n):
            cost_ratio[t] = INDUSTRY_COST[industry] + .65*(cost_ratio[t-1]-INDUSTRY_COST[industry]) + .022*rng.normal() + .18*shocks[t-1]
            op_ratio[t] = INDUSTRY_OPEX[industry] + .52*(op_ratio[t-1]-INDUSTRY_OPEX[industry]) + .017*rng.normal() -.12*shocks[t-1]
        cogs = revenue * np.clip(cost_ratio, .12, .88)
        opex = revenue * np.clip(op_ratio, .12, .70)
        da = revenue * np.maximum(.012, .035 + rng.normal(0,.004,n))
        interest = revenue * np.maximum(.003,.018+rng.normal(0,.004,n))
        other = revenue * rng.normal(.006,.007,n)
        ebt = revenue-cogs-opex-da-interest+other
        taxes = np.maximum(ebt,0)*rng.uniform(.20,.28,n)
        statements = pd.DataFrame(dict(zip(DRIVERS,[revenue,cogs,opex,da,interest,other,taxes])),index=periods)
        companies.append({"company_id":f"LISTED_{i+1:02d}","industry":INDUSTRIES[industry],
                          "currency":"INR","unit":"million","fiscal_calendar":"calendar-year",
                          "filings":[make_filing(p,row,"quarterly") for p,row in statements.iterrows()]})
    return companies


def build_private(n=640, seed=91):
    """Complete fictional latent panel, later masked to emulate actual reporting coverage.

    Metadata snapshots use only period-as-of values. Future realized P&L is reserved for
    the controlled synthetic evaluation; it is not part of model features at origin.
    """
    rng = np.random.default_rng(seed)
    meta, rows = [], []
    ids = [f"PRIVATE_{i:04d}" for i in range(n)]
    years = np.arange(2017,2027)
    for cid in ids:
        idx = int(rng.integers(0,len(INDUSTRIES)))
        age0 = int(rng.integers(2,27))
        employees0 = max(5,int(np.exp(rng.uniform(np.log(8),np.log(1800)))))
        growth = np.clip(INDUSTRY_GROWTH[idx]+rng.normal(0,.065),-.12,.28)
        firm_effect = rng.normal(0,.27)
        cost_center = INDUSTRY_COST[idx]+rng.normal(0,.045)
        op_center = INDUSTRY_OPEX[idx]+rng.normal(0,.04)
        revenue = employees0 * PRODUCTIVITY[idx] * np.exp(firm_effect)
        for t,y in enumerate(years):
            emp = max(3,int(employees0*np.exp((.45*growth+.012)*t+rng.normal(0,.05))))
            if t:
                revenue *= np.exp(growth+rng.normal(0,.075))
            cogs = revenue*np.clip(cost_center+rng.normal(0,.035),.10,.95)
            opex = revenue*np.clip(op_center+rng.normal(0,.025),.06,.85)
            da = revenue*np.clip(.033+rng.normal(0,.009),.008,.07)
            interest = revenue*np.clip(.017+rng.normal(0,.008),.001,.06)
            other = revenue*rng.normal(.004,.012)
            ebt = revenue-cogs-opex-da-interest+other
            tax = max(ebt,0)*rng.uniform(.18,.30)
            rows.append({"company_id":cid,"year":int(y),**dict(zip(DRIVERS,[revenue,cogs,opex,da,interest,other,tax]))})
            meta.append({"company_id":cid,"year":int(y),"industry":INDUSTRIES[idx],
                         "employees":float(emp),"age":age0+t})
    raw = pd.DataFrame(rows).set_index(["company_id","year"]).sort_index()
    panel = reconcile(raw)
    metadata = pd.DataFrame(meta).set_index(["company_id","year"]).sort_index()
    shuffled = rng.permutation(ids)
    # Four nonoverlapping company groups: donors, model selector, interval calibration, test.
    split = {"train":list(shuffled[:370]),"validation":list(shuffled[370:460]),
             "calibration":list(shuffled[460:550]),"test":list(shuffled[550:])}
    return panel, metadata, split


COHORTS = ("zero_history","one_annual","two_annual","four_annual","mixed_quarterly","no_size_anchor")


def make_private_payload(cid, panel, metadata, cohort, origin=2024):
    """Return JSON-like observed snapshot, excluding all future actual earnings."""
    hist = panel.loc[cid].loc[:origin]
    m = metadata.loc[(cid,origin)]
    counts = {"zero_history":0,"one_annual":1,"two_annual":2,"four_annual":4,
              "mixed_quarterly":3,"no_size_anchor":0}
    records = []
    chosen = hist.tail(counts[cohort]) if counts[cohort] > 0 else hist.iloc[:0]
    for year, row in chosen.iterrows():
        if cohort == "mixed_quarterly":
            # Four actual synthetic quarters constructed by the simulator, not by the model.
            # Add one overlapping annual filing, and drop one quarter from oldest year.
            share = np.array([.23,.24,.25,.28])
            for q in range(1,5):
                if year == chosen.index[0] and q == 2:
                    continue
                values = row[DRIVERS]*share[q-1]
                records.append(make_filing(pd.Period(f"{year}Q{q}",freq="Q-DEC"),values,"quarterly"))
            if year == origin:
                records.append(make_filing(pd.Period(str(year),freq="Y-DEC"),row,"annual"))
        else:
            records.append(make_filing(pd.Period(str(year),freq="Y-DEC"),row,"annual"))
    return {"company_id":cid,"industry":str(m.industry),"employees":None if cohort=="no_size_anchor" else float(m.employees),
            "age":float(m.age),"currency":"INR","unit":"million","fiscal_calendar":"calendar-year",
            "metadata_as_of":f"{origin}-12-31","filings":records}


def write_json(path: Path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
