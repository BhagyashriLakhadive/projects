"""Independent forecasting demo using simulated data, not company records."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

SEED = 42

def make_data(n=600):
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    sentiment = rng.choice([-1, 0, 1], n, p=[.23, .46, .31])
    prices = np.empty(n)
    prices[0] = 120
    for i in range(1, n):
        prices[i] = max(10, 50 + .6 * prices[i-1] + .035*i
                        + 3*np.sin(2*np.pi*i/7) + 5*sentiment[i-1]
                        + rng.normal(0, 2.5))
    headlines = np.where(sentiment > 0, "Fictional company reports stronger demand",
                 np.where(sentiment < 0, "Fictional company warns of weaker outlook",
                          "Fictional company publishes routine update"))
    return pd.DataFrame({"date": dates, "revenue_index": prices,
                         "simulated_sentiment": sentiment, "headline": headlines})

def prepare(df):
    data = df.copy().sort_values("date")
    for lag in (1, 7, 14):
        data[f"lag_{lag}"] = data.revenue_index.shift(lag)
    data["rolling_mean_7"] = data.revenue_index.shift(1).rolling(7).mean()
    data["weekday_sin"] = np.sin(2*np.pi*data.date.dt.dayofweek/7)
    data["weekday_cos"] = np.cos(2*np.pi*data.date.dt.dayofweek/7)
    # Prior day text/sentiment is available at forecast time, not same-day future data.
    data["sentiment_lag_1"] = data.simulated_sentiment.shift(1)
    return data.dropna().reset_index(drop=True)

def measures(y, pred):
    return {"mape_pct": round(100*mean_absolute_percentage_error(y, pred), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y, pred))), 3)}

def run():
    data = prepare(make_data())
    cut = int(len(data)*.8)
    train, test = data.iloc[:cut], data.iloc[cut:]
    base = ["lag_1", "lag_7", "lag_14", "rolling_mean_7", "weekday_sin", "weekday_cos"]
    y = test.revenue_index
    results = {"naive_previous_day": measures(y, test.lag_1)}
    for name, features in [("ridge_lags",base),("ridge_lags_plus_simulated_sentiment",base+["sentiment_lag_1"])]:
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(train[features], train.revenue_index)
        results[name] = measures(y, model.predict(test[features]))
    return {"data": "simulated", "train_rows": len(train), "test_rows": len(test),
            "validation": "chronological 80/20, one-step rolling forecasts",
            "models": results}

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
