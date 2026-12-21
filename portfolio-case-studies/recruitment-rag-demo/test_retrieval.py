import unittest
from retrieval import INDEX, answer

class RetrievalTest(unittest.TestCase):
    def test_grounded_scoped_evidence(self):
        result=answer("ARIMA RMSE",profile_id="P001")
        self.assertTrue(result["evidence"])
        self.assertTrue(all(e["profile_id"]=="P001" for e in result["evidence"]))
        self.assertEqual([s["source"] for s in result["grounded_summary"]],[e["source"] for e in result["evidence"]])
    def test_absence(self):
        self.assertEqual(answer("zygomatic architecture").get("status"),"insufficient_evidence")
        with self.assertRaises(ValueError):INDEX.retrieve(" ")
        with self.assertRaises(KeyError):INDEX.retrieve("SQL",profile_id="absent")
    def test_api(self):
        from fastapi.testclient import TestClient
        from app import app
        c=TestClient(app)
        self.assertEqual(c.post("/retrieve",json={"query":"SQL"}).status_code,200)
        self.assertEqual(c.post("/retrieve",json={"query":" "}).status_code,422)
        self.assertEqual(c.post("/retrieve",json={"query":"SQL","profile_id":"absent"}).status_code,404)
if __name__=="__main__":unittest.main()
