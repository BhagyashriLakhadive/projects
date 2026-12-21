import unittest
from workflow import Workflow,REQUIRED
class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.w=Workflow()
        self.case="TEST-CASE";self.client="demo-token-client-a";self.reviewer="demo-token-reviewer-a"
        self.w.create(self.case,self.client)
    def test_access_scope(self):
        for token in ["demo-token-client-b","demo-token-reviewer-b","invalid"]:
            with self.assertRaises(PermissionError):self.w.get(self.case,token)
    def test_state_machine(self):
        with self.assertRaises(ValueError):self.w.transition(self.case,self.client,"submitted")
        for kind in REQUIRED:self.w.put(self.case,self.client,kind,"SAMPLE-document")
        self.w.transition(self.case,self.client,"submitted")
        with self.assertRaises(PermissionError):self.w.put(self.case,self.client,"tax_registration","SAMPLE-revised")
        with self.assertRaises(ValueError):self.w.transition(self.case,self.reviewer,"approved")
        self.w.transition(self.case,self.reviewer,"under_review")
        self.w.transition(self.case,self.reviewer,"approved")
        self.assertEqual(self.w.transition(self.case,self.reviewer,"archived")["status"],"archived")
    def test_api(self):
        from fastapi.testclient import TestClient
        from app import app
        c=TestClient(app);headers={"X-Demo-Token":self.client}
        self.assertEqual(c.post("/cases",json={"case_id":"API-CASE"},headers=headers).status_code,200)
        self.assertEqual(c.get("/cases/API-CASE",headers={"X-Demo-Token":"demo-token-client-b"}).status_code,403)
        self.assertEqual(c.post("/cases/API-CASE/status",json={"status":"submitted"},headers=headers).status_code,409)
if __name__=="__main__":unittest.main()
