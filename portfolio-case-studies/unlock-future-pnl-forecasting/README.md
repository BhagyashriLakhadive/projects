# Financial Statement Forecasting | Multi-Company P&L
**Bhagyashri Lakhadive** · Unlock Future Fintech case study · Statistical forecasting · Sparse-data modeling

Forecast a company's income statement over the next one to two years, including when the company has too little reporting history for a conventional local time-series model.

## Project context and contribution

At Unlock Future Fintech, I was assigned a two-stage financial forecasting problem.

| Assignment | My original contribution | Public portfolio artifact |
|---|---|---|
| Nine listed companies | Completed a forecasting pilot using approximately 20–25 years of quarterly P&L statements per company. Applied exponential smoothing and vector autoregression (VAR), using a conditional switching approach to select a forecast method. Forecast horizon: four or eight quarters. | [Executed quarterly forecasting notebook](notebooks/01_listed_company_pnl_forecasting.ipynb) |
| Approximately 80,000 company records | Designed the workflow for extending the approach to private companies with quarterly, annual, short or absent financial history. Proposed grouping similar companies, using peer financial behavior and tailoring forecast methods to data availability. Expected input was JSON. The wider project was at the ideation and system-design stage; it was not implemented or deployed. | [Executed sparse-history prototype](notebooks/02_sparse_private_company_pnl_design.ipynb) · [Proposed scale-out architecture](docs/architecture.md) |

**Public scope:** This independently reconstructed case study uses generated fictional financial statements, not the original source code or proprietary company data. The nine-company experiment reproduces the methodological idea rather than the original numbers; the private-company experiment is a newly constructed prototype of the proposed design. Its 640-company synthetic study is not an 80,000-company deployment or benchmark.

## Analytical design

```mermaid
flowchart TD
    A[Company filing JSON] --> B[Point-in-time validation and canonical P&L mapping]
    B --> C{Usable history and reporting frequency}
    C -->|Sufficient consecutive quarterly observations| D[Seasonal naive · ETS · VAR]
    C -->|Annual or sparse history| E[Train-only peer grouping]
    C -->|No P&L but observable scale metadata| F[Cold-start cross-sectional estimate]
    C -->|No financial or size anchor| G[Abstain / manual review]
    E --> H[Peer shrinkage · global ridge · flat baseline]
    F --> H
    D --> I[Rolling-origin model selection]
    H --> J[Unseen-company validation by cohort]
    I --> K[Forecast components]
    J --> K
    K --> L[Accounting identities · uncertainty · audit flags]
    L --> M[Quarterly or annual P&L forecast]
```

### 1. Quarterly pilot: model switching

- Ingest canonicalized quarterly records and examine P&L drivers, trends, margins and seasonality.
- Compare a seasonal naive baseline, damped Holt exponential smoothing, additive Holt-Winters and VAR with one or two lags using Statsmodels.
- Gate VAR by number of parameters relative to observations, design conditioning and fitted stability. Transform values and inspect ADF diagnostics on differenced drivers.
- Select using historical rolling origins and both four- and eight-quarter errors on revenue, EBITDA and net profit; hold calibration and test blocks apart.
- Estimate all seven independent drivers, then derive the remaining five P&L lines. Quarterly forecasts sum to annual statement totals.

![Quarterly selected-model forecast](outputs/pilot_forecast.png)

[Selection report](outputs/pilot_selection.csv) · [Model eligibility diagnostics](outputs/pilot_eligibility_diagnostics.json) · [12-line metric report](outputs/pilot_metrics.csv) · [Eight-quarter forecasts](outputs/pilot_forecasts.csv) · [Annual P&L forecasts](outputs/pilot_annual_forecasts.csv).

### 2. Private-company challenge: scarce and mixed-frequency data

A company with one annual filing cannot support a reliable firm-specific ARIMA or VAR. Zero-history estimates are cross-sectional rather than conventional forecasting. Similar companies can provide a prior, but similarity does not guarantee future financial performance.

The prototype uses:

- **Point-in-time JSON ingestion.** Validate period, filing availability, unit, currency, and revisions. Preserve monthly/quarterly/annual distinctions; this particular code accepts quarterly and annual only. Form an annual total from all four observed quarters or use a filed annual total, never a fabricated quarterly history.
- **Peer groups.** Cluster donor companies by industry, standardized log employee count and age. Choose an eligible K-means configuration by train-only silhouette and minimum group size; fall back to industry/cluster/global peers when necessary. Where available, refine the peer pool using observed financial ratios and annualized growth, robustly scaled on donors.
- **Peer shrinkage.** Estimate revenue from a known size anchor and peer productivity for a cold start. For available P&L histories, blend observed growth and financial ratios with robust peer medians, with stronger shrinkage for short histories.
- **Pooled forecasting.** Fit two global ridge models across historical donor-company snapshots for one- and two-year P&L estimates; masked histories teach the model how to use sparse information.
- **Evidence-aware routing.** Compare alternatives by coverage cohort on validation companies. Use separate calibration companies for empirical revenue ranges and unseen companies for final evaluation. Abstain without financial history and a size anchor.

![Sparse data validation](outputs/private_validation.png)

[Peer cluster diagnostics](outputs/private_cluster_diagnostics.csv) · [Cohort model selection](outputs/private_validation.csv) · [Unseen-cohort metrics](outputs/private_test_selected.csv) · [Forecast and abstention audit](outputs/private_audit.csv) · [Coherent annual forecasts and held-out actuals](outputs/private_predictions.csv).

## Measured outcomes of the public experiments

| Experiment | Evidence from the synthetic run |
|---|---|
| Nine-company quarterly pilot | 832 filings; conditional selection chose seasonal naive (4), VAR (4) and Holt-Winters (1). Median eight-quarter revenue WAPE: 6.53%. |
| Sparse company prototype | 640 fictional companies; 75 of 90 unseen test companies forecasted, 15 abstained from due to no history or size anchor. |
| Cold start vs observed history | No-history revenue WAPE: 31.98%; observed-history cohorts: 7.53%–12.36%. |
| Verification | 2 executed notebooks, 13 executed code cells, 16 automated checks passed. |

These are synthetic demonstration findings. They illustrate the increasing difficulty of forecasting without sufficient evidence, not verified performance or business results from Unlock Future. See the [full results and interpretation](docs/results.md).

## P&L accounting contract

All values in this example are INR million; expenses use positive deduction signs, while other income can be signed.

| Modeled independently | Derived exactly |
|---|---|
| Revenue; cost of revenue; cash operating expenses; depreciation and amortization; interest expense; other income (net); tax expense | Gross profit = revenue − cost of revenue; EBITDA = gross profit − cash operating expenses; EBIT = EBITDA − D&A; PBT = EBIT − interest + other income; net profit = PBT − tax |

This simplified taxonomy is not suitable for every sector or reporting standard; actual finance implementations require an approved line-item mapping. Margins are recomputed from coherent amounts. Negative profits are retained, not clipped into positive results.

## Project structure

```text
unlock-future-pnl-forecasting/
├── README.md
├── requirements.txt
├── run_notebooks.py
├── notebooks/
│   ├── 01_listed_company_pnl_forecasting.ipynb
│   └── 02_sparse_private_company_pnl_design.ipynb
├── pnl_forecasting/
│   ├── financials.py          # P&L signs, identities, metrics
│   ├── ingestion.py           # point-in-time JSON parsing and annualization
│   ├── synthetic.py           # reproducible fictional panels
│   ├── pilot.py               # Statsmodels ETS/VAR selection
│   └── peer_forecasting.py    # peer index and pooled ridge evaluation
├── data/                       # JSON samples, contract
├── outputs/                    # computed forecasts, metrics, charts and audit
├── docs/                       # architecture, literature review, results
└── tests/                      # automated behavior checks
```

## Reproduce

Python 3.12 was used for the recorded execution. The notebooks are committed with their executed outputs; no external financial service or original data is needed.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run_notebooks.py
python -m unittest discover -s tests -v
```

The socket-free alternative `python run_notebooks.py --direct` executes each ordinary Python notebook cell in sequence and stores its outputs. The published notebooks were executed through this alternative in a restricted environment that could not open Jupyter kernel sockets.

See [research and method choices](docs/research_notes.md), [system design](docs/architecture.md), [JSON data contract](data/README.md), and [computed experiment findings](docs/results.md).

No client identities, historical proprietary performance numbers, financial recommendations or production deployment claims are included.
