# Demand forecasting and inventory optimization

## Business context

The demand forecasting work at DB Indo Tech Solutions addressed the need to estimate customer demand while limiting overstock and stockouts. Sales history, seasonal patterns and promotional calendars informed the forecast; the goal was to translate a statistical prediction into practical inventory planning.

## Modeling workflow

- Define the target and time grain; analyze demand history, unusual periods, promotional activity and weekly seasonality.
- Engineer time-dependent signals from historical demand and future-known calendar or promotional information.
- Compare conventional time series models (ARIMA), deep learning (LSTM), multivariate modeling (VAR) and additive forecasting methods including Prophet in the original project.
- Evaluate models using **root mean squared error (RMSE)** and **R² score**. Combine complementary predictions in an ensemble, with evaluation preceding combination.
- Use forecast demand, lead time and inventory position to support replenishment decisions.

## Public implementation

[Executed notebook](walkthrough.ipynb) · [Pipeline](demo.py) · [Computed results](example_results.json)

Fictional daily demand includes trend, weekly/monthly seasonality, known promotions and price variation. The notebook compares seasonal naive, conditional least-squares ARIMA, calendar/promotion regression, a two-lag VAR and a recurrent LSTM. It uses expanding-window validation, inverse validation-error ensemble weights and a 28-day unseen test. Prophet was part of the original exploration; the offline implementation uses additive Fourier regression, not the Prophet library.

The notebook also calculates an illustrative reorder quantity for the first seven forecast days using validation lead-time errors for safety stock. Real-world use requires lost-sales/stockout information, lead-time variability, shelf-life and transaction-level cost data. The experiment does not reproduce the original company's business impact or confidential data.

## Results on the synthetic dataset

The lowest holdout RMSE belonged to **Calendar + promotion regression** (7.52 units, R² 0.796). The ensemble achieved RMSE 10.07 and R² 0.634. The blend did not outperform the best individual model in this run; the synthetic result is reported as measured rather than assumed to improve demand forecasting.
