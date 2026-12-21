# Restaurant POS performance analysis, price optimization & sales forecasting

## Business context

A restaurant was experiencing sustained profitability challenges despite favorable location, promotion and product quality. The project assessed whether transaction trends, menu mix, ingredient costs and sales patterns could explain the performance and support better operational planning.

The original YKS case study used POS item-level sales records spanning January 2023 through March 2024 and forecast sales for April–June 2024. Its source reports and Power BI dashboard are available in the [YKS case study repository](https://github.com/BhagyashriLakhadive/YKS-case-study-).

## Analytical approach

1. **Data preparation:** POS transaction records, menu descriptions, quantities, selling prices, discounts and inventory/food costs were assessed. Inconsistent item labels, missing values and duplicate records required cleaning before analysis. Separate item-level and time-indexed datasets served different analytical purposes.
2. **POS performance:** examine daily, hourly and weekday revenue patterns, discount behavior, menu demand and contribution. Visualizations and statistical comparisons help identify patterns rather than assuming a causal explanation.
3. **Menu engineering:** measure item popularity by quantity share and contribution margin by selling revenue less food cost. The popularity and weighted contribution thresholds separate Stars, Plowhorses, Puzzles and Dogs. Recommendations differ by quadrant: protect high-performing items, review costs of popular low-margin items, improve visibility of profitable low-demand items and review underperformers.
4. **Forecasting:** evaluate regression and time-series approaches; the original analysis considered linear regression, decision tree, random forest, ARIMA and LSTM. The original forecasting workflow selected ARIMA; MAPE and residual analysis assessed forecast performance, with prediction intervals to communicate uncertainty rather than relying on a single point forecast.

## Public implementation

[Executed notebook](walkthrough.ipynb) · [Python pipeline](demo.py) · [Computed results](example_results.json) · [SQL analysis](queries.sql)

The synthetic POS dataset is generated with transaction defects, menu cost master data, discounts and realistic weekly/hourly patterns. The notebook checks keys and missing data, calculates item-level contribution after discounts, produces a menu engineering scatter plot, tests menu contribution sensitivity to an illustrative price/volume change, explores time patterns, and compares fixed-horizon forecasts on chronological validation periods. The holdout includes MAE, RMSE, MAPE, R² and assessment of the empirical prediction band. The selected model in this synthetic example need not match the model selected on the original YKS records.

A menu-engineering contribution is not total operating profit; fixed overhead and labor are outside this dataset. A 95% empirical band represents uncertainty, not a guarantee, and the 91-day extrapolation requires separate long-horizon validation.

This public implementation contains fictional POS transactions and independently written code; the original reports remain in the linked case-study repository.

## Results on the synthetic dataset

The reproducible run cleans 36,140 fictional lines and removes 40 duplicate keys. The validation-selected **Random forest** achieved a holdout MAPE of 10.91% and RMSE of INR 4,038; the empirical interval covered 92.9% of 28 observed days. This is a synthetic comparison, not a reproduction of the YKS forecast.
