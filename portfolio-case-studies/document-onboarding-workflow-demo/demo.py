"""Metadata-only client onboarding workflow with fictitious IDs.
No real documents. Demo role parameters are not production authentication.
"""
from dataclasses import dataclass,asdict
import json

@dataclass
class Record:
    document_id:str
    owner_id:str
    document_type:str
    status:str="draft"

class DemoStore:
    def __init__(self):
        self.records={}
        self.audit=[]

    def create(self,owner_id,document_id,document_type):
        if not owner_id or not document_id or document_id in self.records:
            raise ValueError("Invalid or duplicate identifier.")
        if document_type not in {"identity_sample","business_sample","address_sample"}:
            raise ValueError("Only fictional example document types are supported.")
        record=Record(document_id,owner_id,document_type)
        self.records[document_id]=record
        self.audit.append({"document_id":document_id,"action":"created","actor":owner_id})
        return record

    def get(self,document_id,actor,role):
        record=self.records[document_id]
        if role not in {"client","reviewer"}:
            raise PermissionError("Unknown demo role.")
        if role=="client" and record.owner_id!=actor:
            raise PermissionError("Client may only access own records.")
        return record

    def transition(self,document_id,actor,role,new_status):
        record=self.get(document_id,actor,role)
        allowed={"client":{("draft","submitted"),("rejected","draft")},
                 "reviewer":{("submitted","under_review"),("under_review","approved"),("under_review","rejected")}}
        if (record.status,new_status) not in allowed[role]:
            raise ValueError("Invalid workflow transition.")
        record.status=new_status
        self.audit.append({"document_id":document_id,"action":new_status,"actor":actor})
        return record

def run():
    store=DemoStore()
    store.create("CLIENT-EXAMPLE-01","DOC-EXAMPLE-01","business_sample")
    store.transition("DOC-EXAMPLE-01","CLIENT-EXAMPLE-01","client","submitted")
    store.transition("DOC-EXAMPLE-01","REVIEWER-EXAMPLE-01","reviewer","under_review")
    store.transition("DOC-EXAMPLE-01","REVIEWER-EXAMPLE-01","reviewer","approved")
    denied=False
    try:store.get("DOC-EXAMPLE-01","CLIENT-EXAMPLE-02","client")
    except PermissionError:denied=True
    return {"data":"fictitious metadata only","record":asdict(store.records["DOC-EXAMPLE-01"]),
            "cross_client_read_denied":denied,"audit":store.audit}

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
