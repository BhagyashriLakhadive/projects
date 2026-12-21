"""Optional experiment. Requires model download and TensorFlow/PyTorch.
Not used to generate the committed baseline report.
"""
import json
import numpy as np
from sklearn.preprocessing import StandardScaler
from demo import make_data, measures

def finbert_scores(headlines):
    from transformers import pipeline
    classifier = pipeline("sentiment-analysis", model="ProsusAI/finbert", framework="pt", device=-1, top_k=None)
    unique = list(dict.fromkeys(headlines))
    scored = classifier(unique, truncation=True)
    lookup = {}
    for headline, rows in zip(unique, scored):
        probs = {r["label"].lower(): r["score"] for r in rows}
        lookup[headline] = probs.get("positive",0.0)-probs.get("negative",0.0)
    return np.array([lookup[h] for h in headlines])

def run(lookback=14):
    import tensorflow as tf
    data = make_data()
    y = data.revenue_index.to_numpy().reshape(-1,1)
    sentiment = finbert_scores(data.headline.tolist()).reshape(-1,1)
    cutoff = int(len(y)*.8)
    y_scaler = StandardScaler().fit(y[:cutoff])
    sent_scaler = StandardScaler().fit(sentiment[:cutoff])
    y_scaled = y_scaler.transform(y)
    sent_scaled = sent_scaler.transform(sentiment)
    result = {}
    for name, features in [
        ("lstm_baseline", y_scaled),
        ("lstm_finbert", np.column_stack([y_scaled,sent_scaled])),
    ]:
        # Inputs t-lookback through t-1, prediction target t.
        X = np.array([features[t-lookback:t] for t in range(lookback,len(y))])
        target = y_scaled[lookback:]
        train_n = cutoff-lookback
        tf.keras.utils.set_random_seed(42)
        model = tf.keras.Sequential([
            tf.keras.Input(shape=(lookback,X.shape[-1])),
            tf.keras.layers.LSTM(24), tf.keras.layers.Dense(1)
        ])
        model.compile(optimizer="adam",loss="mse")
        model.fit(X[:train_n], target[:train_n], epochs=30, batch_size=32,
                  validation_split=.15, shuffle=False, verbose=0,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)])
        pred = y_scaler.inverse_transform(model.predict(X[train_n:],verbose=0))
        result[name] = measures(y[cutoff:].ravel(), pred.ravel())
    return {"data":"simulated headlines and revenue index", "models":result,
            "validation":"chronological holdout, one-step rolling forecasts"}

if __name__ == "__main__":
    print(json.dumps(run(),indent=2))
