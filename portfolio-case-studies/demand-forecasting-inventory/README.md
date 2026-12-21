# Demand Forecasting and Inventory Analytics

## Project context

Independent example inspired by revenue forecasting, customer analytics and demand planning work. The original business data, source code, implementation and outcomes are not reproduced.

## Business objective

Estimate near-term SKU demand and illustrate how predictions can inform operational inventory planning.

## Data and methodology

Daily simulated SKU records contain a date, product ID, units, known planned price and planned promotion flag. Prepare lag-1/lag-7 demand, past rolling average, weekday and day index. Compare a seasonal-naive baseline, Ridge regression and Random Forest regression on a chronological holdout.

Evaluate **RMSE** in units and **R-squared (R²)** as a complementary measure of explained variance relative to a mean baseline. R² can be negative and is not classification accuracy. Test-period lags use previously observed actuals; the experiment is rolling one-step prediction, not a multi-step forecast.

The illustrative order formula is max(0, estimated demand over lead time + safety stock − example starting inventory). It uses a recent mean and fictional stock; it does not claim an optimized stocking policy or a causal impact on sales or waste.

## Run

```sh
pip install -r ../requirements.txt
python demo.py
```

- [walkthrough.ipynb](walkthrough.ipynb)
- [example_results.json](example_results.json) — independently measured synthetic results.

## Interview preparation / limitations

Be ready to explain data leakage, forecast horizon, periodicity, known future covariates, why seasonal-naive is a benchmark, relative strengths of regression and tree models, and the difference between forecast errors and business KPIs. Real inventory optimization also needs stockouts, lead-time variability, ordering costs and service-level targets.
