# Proposed architecture — heterogeneous company P&L forecasting

## Objective, scope and historical status

The original nine-listed-company pilot was completed. The larger approximately 80,000-company assignment was designed and not executed. This document reconstructs and extends the proposed workflow using research-informed software design; the public code is a small batch prototype, not production infrastructure.

### Business outputs

Generate an approved canonical P&L for one and two future financial years. Where adequate actual quarterly records exist, also produce four/eight-quarter forecasts. For sparse annual records, report annual estimates only. Return a provenance record, horizon, uncertainty, availability cohort, assigned route and review status. Avoid overconfident predictions when evidence is inadequate.

## System design

```mermaid
flowchart LR
  S[JSON snapshots] --> R[Raw immutable storage]
  R --> Q[Schema checks · unit/fiscal mapping · as-of revisions]
  Q --> X[Rejected record quarantine]
  Q --> T[Canonical financial facts and company metadata]
  T --> P[Period coverage and reliability profiling]
  P --> A[Eligible regular series]
  P --> B[Sparse or uneven series]
  P --> C[Cold-start metadata]
  P --> U[Insufficient inputs]
  A --> L[Local ETS/VAR candidates]
  B --> M[Peer index + pooled panel models]
  C --> M
  U --> H[Manual review]
  L --> V[Origin-based backtests]
  M --> W[Entity and time-aware validation]
  V --> E[Model registry and decision policy]
  W --> E
  E --> F[Batch inference]
  F --> Z[Accounting coherence and uncertainty]
  Z --> O[Versioned forecast outputs]
  O --> D[Analyst/consumer reporting]
  O --> N[New filing evaluation and monitoring]
```

### Routing policy

| Actual financial evidence | Forecast route | Native resolution |
|---|---|---|
| Long consecutive quarterly P&L with adequate effective sample | Seasonal naive, ETS and eligible VAR; compare using rolling origins | Quarterly plus annual aggregated totals |
| Short quarterly history or gaps | If complete years can be formed, use annual peer/pooled route; consider a simpler quarterly model only after validation | Annual by default |
| Four or more annual records | Peer-shrunk observed growth and ratios, global model, simple local baseline | Annual |
| Two or three annual records | Shrink local growth heavily; rely on peer/global evidence | Annual |
| One record | Known revenue/size anchor, peer growth and financial ratio estimates | Annual |
| No records, independently observable size metadata | Peer revenue-per-employee or other scale proxy and externally validated cross-sectional/panel model | Annual conditional estimate |
| No history and no reliable anchor | Abstain: request metadata / analyst review | No forecast |

Thresholds need validation by sector, reporting quality and horizon. The prototype tests a few fixed coverage cohorts. The production policy should also handle sparse but nonzero revenue with missing metadata, stale observations, missing metrics, extreme events, business restructuring, noncomparable finance-sector accounts, and limited peer density.

## Input, storage and transformation

- **Raw storage:** append-only versioned JSON, preserving source ID, ingestion timestamp and filing date. No overwriting original values or silently treating unreported terms as zero.
- **Canonical layer:** one financial fact per entity × concept × period × filing version. Store reporting scope (consolidated/standalone), units, currency, fiscal calendar, sign convention, normalization version, source lineage and quality flags. Duplicate keys are temporal revisions, not automatically conflicting records. Use the latest revision published before each forecast cutoff. Convert currency with a defensible period-specific FX policy, not a subsequent known rate.
- **Fiscal-period handling:** separate point-in-time and cumulative YTD data; derive discrete quarter flows by approved subtraction when source cumulative periods are complete and comparable. Do not divide annual totals by four. Complete quarterly flows aggregate into annual flows. If both totals conflict beyond a threshold, review before inference.
- **Coverage profiler:** count distinct usable periods, missing periods, staleness, line-item coverage, frequency, revisions, entity age, and external descriptors. Version masks per cutoff; avoid including subsequently filed information when backtesting.
- **Feature layer:** sector/subsector, size/asset/employment descriptors, company age, latest available revenue, growth, margins, and previous observations. For peer search use scale-normalized features and separate absolute-size anchor. Store availability timestamps; distinguish missing from zero.
- **Sector-specific models:** build separate approved line-item dictionaries, especially for regulated finance/insurance where interest and cost of revenue conventions differ.

## Model and evaluation policy

Local candidates are trained per eligible firm. Seven primitive driver series avoid exact linear dependence among derived totals. Use parsimonious lag orders and assess stationarity, residual autocorrelation, stability, and sensitivity to regime changes. A model may win in validation but fail after a new filing; fallback must be explicit. Seasonal naive is a valid outcome.

For sparse firms, fit a shared model rather than thousands of unreliable independent models. Peer assignment can combine industry distance, known financial behavior and size tier when availability permits. Use cross-sectional scale models for zero-history firms; peer shrinkage with small data count; global nonlinear models may be evaluated if sufficiently labeled historical panels exist. Keep unseen company tests and origin-based evaluation separate. Simulate missingness by masking earlier known data, but also evaluate on genuinely sparse reporting firms; masking is not equivalent to nonrandom missingness.

Selection should use revenue, EBITDA and net profit errors rather than revenue alone, report 4/8 quarters and 1/2 years separately, compare to simple baselines, and track cost-related error priorities. Signed values and near-zero profits make MAPE inappropriate as sole metric. Use MAE, RMSE, WAPE, MASE where defined, bias, interval coverage and coverage/abstention by cohort and industry. For real calibration use more origins and firms, block or entity-aware resampling, and out-of-distribution checks.

### Financial consistency

Use a mapping from modeled independent driver vector b to statement y = S b, with a signed summation matrix. The public code directly computes accounting totals and then sums quarterly flows into annual totals. A production variant could project independent base estimates onto the constraints y = S b using weighted constrained least squares, incorporating modeled error covariance and reporting uncertainty. Domain-approved exceptional income, tax credits and interest treatment may require signed drivers. Do not impose a positive profit constraint.

## Scaling plan (not implemented)

| Component | Proposed production responsibility |
|---|---|
| Ingestion | Stream/chunk provider JSON, validate asynchronously; schema-registry and version management; quarantine malformed batches |
| Storage | Raw object storage, normalized partitioned Parquet or relational/warehouse facts keyed by company and fiscal period |
| Orchestration | Scheduled Python batch workflow; idempotent task keys including as-of date and feature/model versions; retries and dead-letter queue |
| Local modeling | Partition eligible companies, bounded worker pool; avoid unrestricted nested parallelism, cache model state if supported |
| Global modeling | Versioned shared donor models, peer centroids, feature preprocessing and cohort policies; batch inference using matrix operations |
| Forecast registry | Store origin, horizon, taxonomy/model versions, training snapshot hashes, predicted line values, range, anchor, cohort, fallback/review status |
| Quality gates | Point-in-time leakage, schema, identity residual, nonfinite values, missing periods, out-of-range feature and stale model checks |
| Delivery | Company-scoped analytics API or batch export, analyst dashboard, human approval for high-uncertainty forecasts |
| Monitoring | New actual filing reconciliation, errors per industry/horizon/cohort, forecast coverage, abstention, input drift, data lag, failed jobs and compute time |

At 80,000 companies, a local-model-per-company strategy can become expensive and unnecessary. Route by coverage first. For rough sizing, two annual horizons × 12 statement lines × 80,000 entities equals 1.92 million point-value cells before metadata, intervals and variants. This is an arithmetic planning estimate, not actual runtime, storage or tested throughput. Use a representative load test against input volume and latency requirements before committing an SLA.

Security and governance: source authorization, encryption, scoped access, no private-company data publication, audit and retention, and review of sensitive financial assumptions. No production credentials/data or deployment templates are included here.

## Limitations of this public demonstration

- Only INR million and calendar-year quarterly/annual non-cumulative statements supported; no vendor-specific taxonomies, fiscal calendars, currencies, FX, tax credits or actual restatement reconciliation.
- Simulated financials deliberately share industry/size effects; generalization is weaker if real firms depart from those patterns.
- Donor set has available complete histories through 2024. Actual reported/unreported company selection may be informative.
- Peer clustering uses three observable descriptors and refines eligible peers using observed financial ratio/growth similarity; it is not actual clustering on the 80,000-company source records. The pooled estimator uses observed history features in addition to static metadata.
- Empirical revenue bands are illustrative and marginal. No joint full-statement distribution or real-world coverage claim.
- Prototype executes locally; no actual 80,000-company throughput, orchestration, serving, deployment, monitoring infrastructure or company-level application was built.
