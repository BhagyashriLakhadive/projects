"""python -m forecast_service --seed [--track-mlflow]"""
import argparse
import json
import os
from .db import connect
from .ingest import synthetic_data, ingest
from .pipeline import train

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="store_true", help="Upsert fictional demo data")
    parser.add_argument("--track-mlflow", action="store_true", help="Log runs to local MLflow")
    parser.add_argument("--artifact-dir", default=os.getenv("ARTIFACT_DIR","artifacts"))
    args = parser.parse_args()
    with connect() as con:
        if args.seed:
            ingest(con, *synthetic_data())
        metrics = train(con, args.artifact_dir, args.track_mlflow)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
