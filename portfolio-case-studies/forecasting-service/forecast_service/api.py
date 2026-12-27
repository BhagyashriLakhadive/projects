"""Local inference API. Only load artifacts trained by this trusted project."""
import os
from pathlib import Path
from datetime import datetime, timezone
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .db import connect, sql
from .pipeline import next_features, predict, monitor

class ForecastRequest(BaseModel):
    store_id: str = Field(min_length=1, max_length=32)

def create_app(database_url=None, artifact_dir=None):
    app = FastAPI(title="Weekly Demand Forecast", version="1.0")
    artifact = Path(artifact_dir or os.getenv("ARTIFACT_DIR", "artifacts"))/"model.joblib"

    @app.get("/health")
    def health():
        if not artifact.is_file():
            raise HTTPException(503, "Train the local model first")
        return {"status": "ready"}

    @app.post("/forecast")
    def forecast(request: ForecastRequest):
        if not artifact.is_file():
            raise HTTPException(503, "Train the local model first")
        bundle = joblib.load(artifact)
        try:
            with connect(database_url) as con:
                week, frame = next_features(con, request.store_id)
                if week <= bundle["train_through"]:
                    raise ValueError("Requested target overlaps the trained history")
                value = float(predict(bundle["method"], bundle["estimator"], frame)[0])
                # Preserve the first forecast for every store/target/model combination.
                sql(con, """INSERT INTO forecast_log VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(store_id, target_week, model_version) DO NOTHING""",
                    (request.store_id, week, bundle["model_version"], value,
                     datetime.now(timezone.utc).isoformat()))
                saved = sql(con, """SELECT predicted_units FROM forecast_log
                    WHERE store_id=? AND target_week=? AND model_version=?""",
                    (request.store_id,week,bundle["model_version"])).fetchone()[0]
                return {"store_id": request.store_id, "target_week": week,
                        "predicted_units": float(saved), "model_version": bundle["model_version"]}
        except KeyError:
            raise HTTPException(404, "Unknown store")
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/monitor")
    def metrics():
        with connect(database_url) as con:
            return {"mature_forecast_metrics_by_model": monitor(con)}
    return app

app = create_app()
