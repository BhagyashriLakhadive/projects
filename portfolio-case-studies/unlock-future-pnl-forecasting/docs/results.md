# Experiment results — fictional data only

The results below are actual computations from the independently reconstructed demonstration. They are not original employer metrics and must not be presented as such.

## Completed-project reconstruction: nine listed-company pilot

- 9 fictional listed firms and 832 quarterly filings, 84–100 per company.
- Model switching selected seasonal naive for 4 firms, VAR(1) for 2, VAR(2) for 2 and Holt-Winters for 1. The more complex method did not always win.
- On the eight-quarter held-out periods, median across firms of per-line WAPE was **6.53% for revenue**, **23.28% for EBITDA**, and **31.62% for net profit**. Revenue is markedly easier to forecast in this simulated experiment; small signed profit lines can have high relative error.
- The nominal 80% empirical revenue interval covered **76.39%** of 72 held-out company-quarters. Pooling calibration across companies offers more observations but does not establish calibration for any individual firm.
- Maximum absolute accounting identity discrepancy in forecast annual statements was approximately 1.14 × 10⁻¹² INR million (floating-point noise).

![Rolling validation comparisons](../outputs/pilot_model_selection.png)

The [pilot selection table](../outputs/pilot_selection.csv) and [all-line evaluation at 4 and 8 quarters](../outputs/pilot_metrics.csv) provide the raw computed results. The [forecast plot](../outputs/pilot_forecast.png) deliberately shows an actual VAR-selected case where EBITDA holdout predictions diverge from observed EBITDA. The model policy should be investigated further before applying it to actual companies.

## Proposed 80,000-company design: synthetic proof of concept

The public demonstration uses a reproducible generated panel of 640 companies, including separate 370-company training donor, 90-company validation, 90-company calibration and 90-company unseen test partitions. Training and evaluation company IDs are non-overlapping. The 7,400 pooled training examples use historical origins and masks, rather than 7,400 independent companies.

K-means selected four eligible clusters (silhouette 0.244); this modest separation is not proof that industries form distinct clusters. The observed-financial-neighbor refinement and peer fallback reduce reliance on one hard partition. Peer shrinkage was selected on validation for the one-, two-, four-record and mixed-frequency cohorts. A flat peer-productivity baseline, not pooled ridge, won the no-history cohort in this run.

| Test cohort | Validation-selected method | Test revenue WAPE | EBITDA WAPE | Net profit WAPE |
|---|---|---:|---:|---:|
| Four annual records | Peer shrinkage | 7.53% | 22.08% | 34.69% |
| Mixed quarterly/annual records | Peer shrinkage | 7.77% | 28.94% | 41.27% |
| One annual record | Peer shrinkage | 12.36% | 24.95% | 40.84% |
| Two annual records | Peer shrinkage | 8.87% | 18.31% | 26.66% |
| No financial history, observable size metadata | Flat peer-productivity baseline | 31.98% | 54.12% | 64.13% |
| No financial history and no size anchor | Abstain | — | — | — |

75 of 90 unseen test companies received annual estimates for both horizons. The other 15 were deliberately abstained from because neither history nor scale metadata was present. Nominal 80% empirical revenue-band coverage was 76.0% across 150 company-years. All saved point P&L statements satisfy accounting identities (maximum discrepancy zero at generation).

![Observed error by reporting coverage](../outputs/private_holdout.png)

The cold-start result is substantially weaker than the observed-history cohorts; the uncertainty is a real methodological challenge, not something to hide with an attractive accuracy statistic. The pooled ridge model was eligible but not selected in the observed synthetic comparison. Global nonlinear models or hierarchical shrinkage could be evaluated with a genuinely heterogeneous labeled panel, not assumed superior.

## Execution and verification

Both notebooks contain actual captured output tables and figures: seven executed Python code cells in the quarterly notebook and six in the private-company notebook. All 16 automated checks passed; see [verification output](../outputs/verification.txt). The record of execution uses the direct standard-Python-cell runner because Jupyter kernel sockets were restricted in the build environment; notebook format validation passed. The normal notebook-kernel runner is included, but was not exercised successfully here.

All sources, models, data and evaluation decisions used for the independent reproduction are documented in the repository. Actual employer results remain private and were not inferred from the simulated values.
