# Research review and method selection

## Research question

How can one generate coherent financial-statement forecasts across a heterogeneous company population when some firms have decades of quarterly statements and others have a few annual observations or no observable financial histories?

The historical assignment and its proposed expansion motivated the research. The techniques below were explored for the independent public reconstruction; only the methods explicitly marked **implemented** appear in the executed prototype.

## Approach by evidence availability

| Method | Relevant situation | Main advantages and trade-offs | Status |
|---|---|---|---|
| Seasonal naive | Quarterly history and repeatable seasonality | Essential, low-variance benchmark; cannot adapt well to trend shifts | Implemented |
| Damped Holt / Holt-Winters | Moderately long quarterly history with trend or seasonality | Parsimonious and interpretable; components may not capture relationships across series | Implemented using Statsmodels |
| VAR on transformed differences | Multiple correlated, regularly observed drivers and sufficient effective sample | Learns lagged interactions; parameter growth, collinearity and unstable extrapolation can cause problems | Implemented with stability/size gates |
| Bayesian VAR / regularized VAR | Many drivers relative to observations | Shrinks lag coefficients; tuning and priors must be validated | Proposed extension |
| VECM | Nonstationary financial drivers with empirically supported cointegrating relationships | Can represent equilibrium deviations; cointegration rank and sample adequacy must be justified | Proposed extension |
| SARIMA / dynamic regression | Long regular histories; pronounced lag or seasonal structure | Flexible autocorrelation and dated external regressors; fragile for tiny samples | Candidate for future comparison |
| Industry / peer ratio model | One or a few company financial statements | Interpretable, estimate with relatively low data requirements; peer selection and structural differences matter | Implemented |
| Sample-size shrinkage | Short observed financial history | Balances company-specific signal with cross-company evidence; fixed shrinkage is a heuristic | Implemented |
| Hierarchical Bayesian model | Multiple industries and uneven company histories | Partial pooling with learned group variance and posterior uncertainty; computational and modeling cost | Proposed extension |
| Pooled global ridge | Large company universe, short individual histories | Shares information across entities and permits observable metadata; bias if source firms differ from target firms | Implemented |
| Global gradient boosting / probabilistic trees | Larger labeled panel with nonlinear effects | Can use richer business descriptors and interactions; requires careful grouped/time-aware evaluation and calibration | Proposed extension |
| Mixed-frequency state space / temporal disaggregation | Genuine high-frequency indicators plus annual totals | Models aggregation explicitly; disaggregation is estimation, never additional observed statements | Proposed only |
| Financial statement identity reconciliation | All routes | Coherent outputs and auditable assumptions; uncertainty for derived lines requires joint modeling | Bottom-up implemented; constrained covariance-based revision proposed |

## Why forecast locally for nine listed companies?

The pilot has 80–100 observations per firm in the original task range: 20–25 years × four quarters. A damped trend or seasonal model can remain relatively stable when the available record count is limited. An unrestricted VAR(p) with k endogenous variables estimates roughly k(1+kp) coefficients before any additional deterministic terms. With seven modeled drivers and lag two, that is 105 coefficients across the system (15 per equation). It is unnecessary and risky to model gross profit, EBITDA and net profit as independent VAR variables when they are exact accounting combinations.

The public implementation uses log1p for nonnegative amounts and asinh for signed other income, models standardized first differences for VAR, reconstructs the level paths and checks stability. An augmented Dickey-Fuller statistic for differences is recorded as a diagnostic rather than a blanket eligibility rule. It is not proof of stationarity with limited observations. Structural breaks, reporting definitions and seasonality should be examined individually.

Expanding, nonoverlapping validation windows compare requested four- and eight-quarter horizons, satisfying the temporal-ordering principle in [1]. Exponential smoothing and damped trend are supported by [2,3]; VAR and stability checks are described by [4,5].

## Why share information across companies?

A firm with zero observations is a cold start. A firm with one fiscal-year record has a size anchor, not an identifiable univariate time-series growth process. With two observations, a growth rate is measurable but extremely uncertain. The cross-learning literature [6] motivates testing global models against independent local forecasts, even when groups are not perfectly homogeneous. Peer benchmarking research [7] motivates using economic similarity rather than assuming sector membership alone identifies good reference companies.

The prototype uses K-means on observable industry, age and log employment. For firms with actual P&L, the peer pool is refined by robustly scaled distances over observed line-item/revenue ratios and annualized growth when available; zero-history firms do not have those features. Features must be observable at the origin and comparable across industries. Raw revenue levels can dominate clustering; scale-standardized or ratio-based features plus separately modeled levels avoid this problem. Silhouette and group size are diagnostics rather than guarantees of forecast effectiveness [8].

The shrinkage formula is intentionally simple: for n observed annual records, blend own ratios with peer medians using w=n/(n+3); annualized growth uses w=(n-1)/(n-1+3) when measurable. The weights are demonstration choices, not recovered original settings or empirically fitted Bayesian priors. A proper hierarchical model could estimate group and entity variation and borrow strength adaptively [9].

A zero-history firm may have no sales, high costs or no reliable size proxy. If industry and an independently observed employee/asset measure are available, predict a conditional estimate using peer productivity and a cross-sectional/global model; if no scale anchor exists, abstain. Industry-only currency forecasts are not defensible without extra scale assumptions. Validate on withheld companies, not a random row split [10]. Ensure donor histories and any external predictors are available by the selected origin, and use separately withheld calibration companies.

## Frequency, missing data and economic constraints

Annual P&L is a flow total, not four observed quarterly values. Where complete quarterly periods exist, aggregate actual four-quarter totals. If both annual and quarterly filings exist, reconcile discrepancies rather than double-counting. A yearly report with no observed quarters remains annual. Indicator-based benchmarking/Denton or Chow–Lin methods are possible if a genuine higher-frequency series exists [11]; an explicit state-space observation equation is required for more sophisticated mixed-frequency modeling [12]. The code does not implement annual-to-quarterly estimation.

Use a normalized JSON contract with company, reporting periods, currency/unit, filing availability, revision and canonical line names. The SEC EDGAR JSON API [13] is a useful public reference for versioned XBRL facts on listed entities; it is not a source for the confidential private-company population and is not called by this portfolio.

A forecast must satisfy arithmetic identities. The prototype forecasts seven primitives and derives five totals, retaining valid signed profits. Hierarchical reconciliation [14] motivates coherent forecasts; signed financial identities require a tailored constraint matrix rather than naive aggregation. MinT or constrained least squares could reconcile independently modeled financial subtotals with an estimated forecast-error covariance. Marginal intervals should not be arithmetically added; joint simulation can produce coherent simulated P&L scenarios.

## Sources (research bibliography)

1. Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., “Time series cross-validation” — https://otexts.com/fpp3/tscv.html (rolling-origin and multi-step assessment).
2. Hyndman & Athanasopoulos, “Exponential smoothing” — https://otexts.com/fpp3/exponential-smoothing.html (damped trends and seasonality).
3. Statsmodels, `ExponentialSmoothing` documentation — https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html (actual API used).
4. Hyndman & Athanasopoulos, “Vector autoregressions,” advanced forecasting — https://otexts.com/fpp3/advanced.html (interdependent series).
5. Statsmodels, `VARResults.is_stable` — https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.is_stable.html ; `VECM` — https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.vecm.VECM.html (stability checking and cointegration extension).
6. Montero-Manso, P., & Hyndman, R. J. (2021). “Principles and algorithms for forecasting groups of time series: Locality and globality.” *International Journal of Forecasting*, 37(4), 1632–1653. https://doi.org/10.1016/j.ijforecast.2021.03.004 (cross-company global vs local models).
7. CFA Institute Research and Policy Center (2024), “For the Analyst: Peer Benchmarking Methods to Improve Earnings Forecasts” — https://rpc.cfainstitute.org/blogs/enterprising-investor/2024/for-the-analyst-peer-benchmarking-methods-to-improve-earnings-forecasts (peer financial comparability).
8. Scikit-learn, `KMeans` — https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html ; silhouette score — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html ; `StandardScaler` — https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html (cluster fitting and preprocessing).
9. PyMC examples, “A Primer on Bayesian Methods for Multilevel Modeling” — https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/multilevel_modeling.html (partial pooling; future extension).
10. Scikit-learn, `GroupKFold` — https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html (non-overlapping entity validation; this implementation uses explicit disjoint partitions).
11. IMF, *Quarterly National Accounts Manual* (2017), Ch. 6, “Benchmarking and Reconciliation” — https://www.elibrary.imf.org/view/book/9781475589870/ch006.xml (Denton and temporal benchmarking).
12. Statsmodels, `DynamicFactorMQ` — https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.dynamic_factor_mq.DynamicFactorMQ.html (mixed-frequency observation modeling; documented monthly/quarterly specification is not a directly applicable annual/quarterly solution).
13. SEC, “EDGAR Application Programming Interfaces” — https://www.sec.gov/search-filings/edgar-application-programming-interfaces (JSON financial fact reference).
14. Hyndman & Athanasopoulos, “Forecasting hierarchical and grouped time series” — https://otexts.com/fpp3/hierarchical-forecasting.html (coherent forecast reconciliation).

These sources support general method choices. They do not verify the historical employer project, the 80,000-company design, or the numerical results of this synthetic study.
