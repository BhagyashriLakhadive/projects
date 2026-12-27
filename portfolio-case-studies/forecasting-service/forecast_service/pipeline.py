"""Leakage-aware model selection, artifact creation and monitoring."""
from datetime import date, timedelta
from pathlib import Path
import hashlib
import json
import math
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .db import sql

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"
FEATURES = ["capacity", "lag_1", "lag_2", "lag_4", "mean_4", "sin_week", "cos_week"]

def season(week):
    i = date.fromisoformat(week).isocalendar().week
    angle = 2 * math.pi * (i-1) / 52
    return math.sin(angle), math.cos(angle)

def assert_contiguous(con):
    rows = sql(con, "SELECT store_id, week FROM weekly_sales ORDER BY store_id, week").fetchall()
    previous = {}
    for sid, week in rows:
        d = date.fromisoformat(week)
        if sid in previous and d - previous[sid] != timedelta(weeks=1):
            raise ValueError(f"Missing week for {sid}; resolve upstream gaps")
        previous[sid] = d

def feature_frame(con):
    assert_contiguous(con)
    cursor = sql(con, (SQL_DIR / "features.sql").read_text())
    frame = pd.DataFrame(cursor.fetchall(), columns=[d[0] for d in cursor.description])
    if frame.empty:
        raise ValueError("At least five weeks are required")
    frame[["sin_week", "cos_week"]] = pd.DataFrame(
        frame.week.map(season).tolist(), index=frame.index)
    for column in ["target", *FEATURES]:
        frame[column] = frame[column].astype(float)
    return frame

def score(actual, prediction):
    a, p = np.asarray(actual, float), np.asarray(prediction, float)
    if len(a) == 0:
        return {"observations": 0, "mae": None, "rmse": None, "wape_pct": None}
    err = np.abs(a-p)
    denom = np.abs(a).sum()
    return {"observations": int(len(a)), "mae": float(err.mean()),
            "rmse": float(np.sqrt(np.mean((a-p)**2))),
            "wape_pct": float(100*err.sum()/denom) if denom else None}

def splits(frame):
    weeks = sorted(frame.week.unique())
    if len(weeks) < 20:
        raise ValueError("At least 20 usable weeks required")
    i, j = int(len(weeks)*0.70), int(len(weeks)*0.85)
    return frame[frame.week < weeks[i]], frame[(frame.week >= weeks[i]) & (frame.week < weeks[j])], frame[frame.week >= weeks[j]]

def model():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))

def predict(method, estimator, frame):
    if method == "persistence":
        return frame.lag_1.to_numpy()
    if method != "ridge":
        raise ValueError("Unknown model")
    return np.maximum(0, estimator.predict(frame[FEATURES]))

def train(con, artifact_dir, track_mlflow=False):
    frame = feature_frame(con)
    train_data, validation, test = splits(frame)
    ridge = model().fit(train_data[FEATURES], train_data.target)
    methods = ["persistence", "ridge"]
    val = {m: score(validation.target, predict(m, ridge, validation)) for m in methods}
    selected = min(methods, key=lambda name: val[name]["mae"])
    development = pd.concat([train_data, validation])
    refitted = model().fit(development[FEATURES], development.target)
    holdout = {m: score(test.target, predict(m, refitted, test)) for m in methods}
    # Selection based only on validation; holdout is not used to change the choice.
    # Refit on all observed data for subsequent one-week-ahead local serving.
    serving_model = model().fit(frame[FEATURES], frame.target) if selected == "ridge" else None
    data_hash = hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()[:12]
    version = f"{selected}-{data_hash}"
    metrics = {"data": "synthetic demonstration unless caller supplies authorized data",
               "model_version": version, "selected": selected,
               "split": {"train_last_week": train_data.week.max(),
                         "validation_first_week": validation.week.min(),
                         "validation_last_week": validation.week.max(),
                         "test_first_week": test.week.min(), "test_last_week": test.week.max()},
               "validation": val, "holdout": holdout}
    path = Path(artifact_dir); path.mkdir(parents=True, exist_ok=True)
    joblib.dump({"method": selected, "estimator": serving_model, "features": FEATURES,
                 "model_version": version, "train_through": frame.week.max()}, path/"model.joblib")
    (path/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if track_mlflow:
        import mlflow
        import os
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db"))
        mlflow.set_experiment("weekly-demand-reference")
        for name, v in val.items():
            with mlflow.start_run(run_name=f"validation-{name}"):
                mlflow.log_param("model", name)
                mlflow.log_metrics({k: x for k,x in v.items() if x is not None})
        with mlflow.start_run(run_name=f"holdout-{selected}"):
            mlflow.log_param("selected_using", "validation_mae")
            mlflow.log_param("model_version", version)
            mlflow.log_metrics({k: x for k,x in holdout[selected].items() if x is not None})
            mlflow.log_artifact(str(path/"metrics.json"))
    return metrics

def next_features(con, store_id):
    store = sql(con, "SELECT capacity FROM stores WHERE store_id=?", (store_id,)).fetchone()
    if store is None:
        raise KeyError(store_id)
    rows = sql(con, "SELECT week, units FROM weekly_sales WHERE store_id=? ORDER BY week DESC LIMIT 4",
               (store_id,)).fetchall()
    if len(rows) < 4:
        raise ValueError("Four observed weeks required")
    dates = [date.fromisoformat(r[0]) for r in rows]
    if any(a-b != timedelta(weeks=1) for a,b in zip(dates, dates[1:])):
        raise ValueError("Recent sales history has gaps")
    week = (dates[0]+timedelta(weeks=1)).isoformat()
    values = [r[1] for r in rows]
    sin, cos = season(week)
    frame = pd.DataFrame([[store[0], values[0], values[1], values[3], np.mean(values), sin, cos]], columns=FEATURES)
    return week, frame

def monitor(con, model_version=None):
    statement = (SQL_DIR/"monitor.sql").read_text().rstrip().removesuffix(";")
    if model_version:
        statement = "SELECT * FROM (" + statement + ") scored WHERE model_version=?"
    rows = sql(con, statement, (model_version,) if model_version else ()).fetchall()
    by_model = {}
    for version, _, _, forecast, actual in rows:
        pair = by_model.setdefault(version, ([], []))
        pair[0].append(actual); pair[1].append(forecast)
    return {v: score(a, p) for v, (a,p) in by_model.items()}
