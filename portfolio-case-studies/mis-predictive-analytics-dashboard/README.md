# Financial MIS predictive analytics and scenario planning

## Business context

A financial MIS platform should communicate more than historical KPIs: owners and finance teams need a forward-looking benchmark, a defensible range of possible performance, and the ability to explore how changing assumptions might affect revenue. My work on the predictive analytics design has focused on time-series methods and scenario analysis, with technical forecasts expressed in business-readable terms.

## Analytical design

1. **Data health:** validate record identity, period completeness, missing months, units and unusual values. Distinguish legitimate seasonal spikes from errors and retain the original records with a treatment log.
2. **Forecast engine:** compare eligible methods on identical chronological rolling-origin validation windows. Use a separate final holdout. The independent implementation includes mean, naive, seasonal naive, drift, Holt, Holt-Winters, ARIMA and trend-seasonal regression.
3. **Diagnostic evaluation:** calculate RMSE, MAE, MAPE and MASE relative to a seasonal-naive benchmark. Construct empirical 80% and 95% prediction ranges and assess holdout coverage.
4. **Business view:** summarize future revenue in INR lakh, month-on-month and year-on-year growth, Indian financial-year quarter and conservative/optimistic bands.
5. **Scenario analysis:** use multiple regression with visits, marketing expenditure and seasonal terms to compare conditional changes under different driver assumptions. Correlation and regression quantify association, not causality.

## Public implementation

[Executed analytics notebook](walkthrough.ipynb) · [Forecast and scenario pipeline](demo.py) · [Computed results](example_results.json) · [Offline dashboard](dashboard.html)

The example generates a fictional monthly financial series and incorporates a confirmed duplicate, a missing period, an incomplete last month and a possible unusual observation. It demonstrates model selection with chronological backtesting, prediction intervals, actual-versus-forecast and a conditional scenario table. The generated HTML places business outlook first and technical diagnostics separately. Open the HTML locally in a browser for the dashboard view.

The MIS is an independent analytical implementation, not the private application's source code or its production dashboard. The example's validation sample is small; intervals and selected models require confirmation on actual financial data.

## Results on the synthetic dataset

The selected model was Holt-Winters, with six-month holdout RMSE of INR 1.10 lakh, MASE 0.281 and MAPE 2.36%. The reported interval covered 100% of just six periods, so coverage is descriptive rather than proof of calibration.
