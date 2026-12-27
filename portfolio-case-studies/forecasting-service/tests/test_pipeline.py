import os
from pathlib import Path
import tempfile
import unittest
from datetime import date, timedelta
from fastapi.testclient import TestClient
from forecast_service.db import connect, sql
from forecast_service.ingest import synthetic_data, ingest
from forecast_service.pipeline import feature_frame, splits, train, monitor, score
from forecast_service.api import create_app

class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.url = os.getenv("TEST_DATABASE_URL", "sqlite:///"+str(Path(self.temp.name)/"test.db"))
        self.artifacts = Path(self.temp.name)/"artifacts"
        with connect(self.url) as con:
            # TEST_DATABASE_URL must point to an isolated disposable database.
            for table in ["forecast_log","weekly_sales","stores"]:
                sql(con, f"DROP TABLE IF EXISTS {table}")
            self.stores, self.sales = synthetic_data()
            ingest(con, self.stores, self.sales)

    def test_ingest_and_features(self):
        with connect(self.url) as con:
            ingest(con, self.stores, self.sales)
            self.assertEqual(sql(con,"SELECT COUNT(*) FROM weekly_sales").fetchone()[0],416)
            f=feature_frame(con)
            row=f.iloc[0]
            self.assertEqual(row.lag_1, next(v for s,w,v in self.sales if s==row.store_id and
                w==(date.fromisoformat(row.week)-timedelta(weeks=1)).isoformat()))
            a,b,c=splits(f)
            self.assertLess(a.week.max(),b.week.min())
            self.assertLess(b.week.max(),c.week.min())
            with self.assertRaises(ValueError):
                ingest(con, self.stores, [self.sales[0], self.sales[0]])

    def test_gap_rejected(self):
        with connect(self.url) as con:
            sql(con,"DELETE FROM weekly_sales WHERE store_id=? AND week=?",self.sales[2][:2])
            with self.assertRaises(ValueError):
                feature_frame(con)

    def test_train_serve_monitor(self):
        with connect(self.url) as con:
            m=train(con,self.artifacts)
        self.assertTrue((self.artifacts/"metrics.json").exists())
        self.assertEqual(m["selected"],min(m["validation"],key=lambda k:m["validation"][k]["mae"]))
        client=TestClient(create_app(self.url,self.artifacts))
        self.assertEqual(client.get("/health").status_code,200)
        self.assertEqual(client.post("/forecast",json={"store_id":"unknown"}).status_code,404)
        r=client.post("/forecast",json={"store_id":"S1"})
        self.assertEqual(r.status_code,200,r.text)
        body=r.json()
        self.assertGreaterEqual(body["predicted_units"],0)
        self.assertEqual(client.post("/forecast",json={"store_id":"S1"}).json(),body)
        self.assertEqual(client.get("/monitor").json()["mature_forecast_metrics_by_model"],{})
        with connect(self.url) as con:
            ingest(con,self.stores,[("S1",body["target_week"],150)])
            result=monitor(con)
        self.assertEqual(result[body["model_version"]]["observations"],1)
        self.assertAlmostEqual(result[body["model_version"]]["mae"],abs(150-body["predicted_units"]))
        self.assertIsNone(score([0],[1])["wape_pct"])

if __name__ == "__main__":
    unittest.main()
