# Restaurant POS Performance and Menu Engineering

## Project context and source

The existing [YKS public case-study repository](https://github.com/BhagyashriLakhadive/YKS-case-study-) contains a pricing-optimization report, a Power BI file and a dashboard-export PDF. The report describes historical POS item transactions from January 2023 to March 2024, exploratory/statistical analysis, sales forecasting and menu engineering. The dashboard covers executive KPIs, menu performance, revenue leakage, profitability and operations. This independent demo illustrates selected methods without copying client transactions, proprietary documents, actual prices or business metrics.

## Business objectives

- Understand revenue, ordering, peak-demand and discount patterns.
- Evaluate item popularity and estimated contribution to support menu decisions.
- Provide reproducible data preparation for a dashboard.

## Data preparation and methodology

Simulated POS lines contain invoice ID, timestamp, item/category, quantity, unit price, unit food cost and discount rate. Gross revenue = quantity × selling price; net revenue = gross minus discount; estimated contribution = net revenue minus item cost. This is **not** accounting net profit because overheads, taxes and other costs are excluded.

Menu engineering in this demo uses popularity cutoff 70% of average item units, and margin cutoff the weighted mean contribution per unit across items. Items map to Star (high/high), Plowhorse (high/low), Puzzle (low/high), Dog (low/low). These are chosen demonstration thresholds, not an assertion that the original report used this exact formula. Categories support investigation, not automatic pricing changes.

## Run

```sh
pip install -r ../requirements.txt
python demo.py
```

- [walkthrough.ipynb](walkthrough.ipynb) — explores the synthetic data and menu classes.
- [queries.sql](queries.sql) — example SQL for category contribution and sale-hour aggregation.
- [example_results.json](example_results.json) — outputs from the independent synthetic demo.
- [Original public YKS case study and Power BI assets](https://github.com/BhagyashriLakhadive/YKS-case-study-).

## Rebuild a dashboard from the demo

From Python, call `calculate(make_data())` and export the two returned DataFrames as CSV for Power BI. Create separate KPI cards for net revenue, total discounts, estimated contribution and average invoice value; line/bar visuals for hour, weekday and category; a menu class distribution; slicers for category/date. Validate the row grain, invoice aggregation and metric definitions before interpreting any dashboard.

## Interview preparation / limitations

Explain the POS grain, discount effect, contribution versus profit, popularity/low-margin tradeoffs, threshold sensitivity and why causality cannot be inferred from descriptive patterns. The original report also describes forecasting methods; this demo focuses on the POS/menu analysis, not replication of the report's forecasts.
