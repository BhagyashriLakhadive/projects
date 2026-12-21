# Hybrid stock-price forecasting with LSTM and FinBERT

## Objective

Historical price and trading volume alone do not necessarily capture information from earnings announcements, financial news or macroeconomic events. This project explored combining numerical market history with financial-text sentiment to improve next-session closing-price forecasts.

## Methodology

- **Market pipeline:** clean historical prices and volume, incorporate available macroeconomic indicators and calculate lagged returns and volatility. Normalize numerical features using a MinMaxScaler fitted only on training observations. Transform the features into 60-trading-session sequences.
- **News pipeline:** tokenize financial headlines and process them through FinBERT, a language model trained to classify financial sentiment. Positive, negative and neutral probabilities represent additional context rather than a standalone predictor.
- **Temporal alignment:** only information available by the forecast cutoff enters a sequence. A headline published after market close is assigned to a later eligible session; exchange holidays and time zones matter when working with actual exchanges.
- **Modeling:** compare an LSTM using market features with an LSTM receiving additional sentiment features. Evaluate both against persistence (previous closing price), using chronological validation and test sets.

The original project reported a **3.5% relative reduction in MAPE against the baseline model**. This is a historical project result, not the result of the synthetic experiment below.

## Reproducible experiment

[Executed notebook](walkthrough.ipynb) · [Python pipeline](demo.py) · [NumPy LSTM implementation](../lstm.py) · [Computed results](example_results.json)

The notebook generates fictional market prices and news event times, aligns events, trains two recurrent models using real LSTM gates and backpropagation through time, and compares MAPE, RMSE, MAE and R² on unseen dates. Sentiment probabilities are simulated for the offline run. The separate [FinBERT and market data adapter](optional_lstm_finbert.py) supports inference on provided headline records and market-data ingestion:

```bash
pip install transformers torch yfinance
python optional_lstm_finbert.py timestamped_headlines.csv scored_headlines.csv
```

The adapter requires model downloads and external data access; the notebook does not claim that simulated probabilities are FinBERT predictions. The original model and private source data are not included. The experiment is a forecasting study, not a trading strategy.

## Results on the synthetic dataset

On unseen synthetic dates, the price-only LSTM had MAPE 2.84%, the sentiment model 2.76% (a 2.82% relative reduction), and the previous-close benchmark 0.46%. The persistence baseline outperformed both neural models; the hybrid improvement alone is not evidence of a useful trading model.
