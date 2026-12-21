"""SQLite-based fictional client onboarding with scoped actors and an audit trail.
Metadata only; no production identity verification or confidential document storage.
"""
import sqlite3
import hashlib
from datetime import datetime,timezone

ACTORS={"demo-token-client-a":("C001","client"),"demo-token-client-b":("C002","client"),
        "demo-token-reviewer-a":("R001","reviewer"),"demo-token-reviewer-b":("R002","reviewer")}
SCOPES={"R001":{"C001"},"R002":{"C002"}}
REQUIRED={"business_registration","tax_registration","address_evidence"}

class Workflow:
    def __init__(self,path=":memory:"):
        self.db=sqlite3.connect(path,check_same_thread=False)
        self.db.row_factory=sqlite3.Row
        self.db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, owner TEXT NOT NULL,status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS documents(case_id TEXT NOT NULL,kind TEXT NOT NULL,revision INTEGER NOT NULL,digest TEXT NOT NULL,
            PRIMARY KEY(case_id,kind),FOREIGN KEY(case_id) REFERENCES cases(id));
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,case_id TEXT NOT NULL,actor TEXT NOT NULL,action TEXT NOT NULL,
            timestamp TEXT NOT NULL,FOREIGN KEY(case_id) REFERENCES cases(id));
        """)
    def auth(self,token):
        if token not in ACTORS:raise PermissionError("Unknown demo token")
        return ACTORS[token]
    def record(self,case,actor,action):
        self.db.execute("INSERT INTO audit(case_id,actor,action,timestamp) VALUES(?,?,?,?)",
                        (case,actor,action,datetime.now(timezone.utc).isoformat()))
    def create(self,case,token):
        actor,role=self.auth(token)
        if role!="client":raise PermissionError("Client role required")
        if not case or len(case)>60:raise ValueError("Invalid case identifier")
        try:
            with self.db:
                self.db.execute("INSERT INTO cases VALUES(?,?,?)",(case,actor,"draft"))
                self.record(case,actor,"created")
        except sqlite3.IntegrityError:raise ValueError("Case already exists")
        return self.get(case,token)
    def allowed(self,case,token):
        actor,role=self.auth(token)
        row=self.db.execute("SELECT * FROM cases WHERE id=?",(case,)).fetchone()
        if row is None:raise KeyError(case)
        if (role=="client" and row["owner"]!=actor) or (role=="reviewer" and row["owner"] not in SCOPES[actor]):
            raise PermissionError("Case outside assigned scope")
        return actor,role,row
    def get(self,case,token):
        _,_,row=self.allowed(case,token)
        docs=[dict(r) for r in self.db.execute("SELECT kind,revision,digest FROM documents WHERE case_id=? ORDER BY kind",(case,))]
        return {**dict(row),"documents":docs,"missing":sorted(REQUIRED-{d["kind"] for d in docs})}
    def put(self,case,token,kind,fictional_text):
        actor,role,row=self.allowed(case,token)
        if role!="client" or row["status"]!="draft":raise PermissionError("Only client-owned draft cases can be changed")
        if kind not in REQUIRED or not fictional_text.startswith("SAMPLE-") or len(fictional_text)>1000:
            raise ValueError("Only supported fictional sample metadata accepted")
        digest=hashlib.sha256(fictional_text.encode()).hexdigest()
        with self.db:
            self.db.execute("""INSERT INTO documents VALUES(?,?,1,?)
                ON CONFLICT(case_id,kind) DO UPDATE SET revision=revision+1,digest=excluded.digest""",(case,kind,digest))
            self.record(case,actor,f"document_saved:{kind}")
        return self.get(case,token)
    def remove(self,case,token,kind):
        actor,role,row=self.allowed(case,token)
        if role!="client" or row["status"]!="draft":raise PermissionError("Draft client role required")
        with self.db:
            cur=self.db.execute("DELETE FROM documents WHERE case_id=? AND kind=?",(case,kind))
            if not cur.rowcount:raise KeyError(kind)
            self.record(case,actor,f"document_removed:{kind}")
        return self.get(case,token)
    def transition(self,case,token,status):
        actor,role,row=self.allowed(case,token)
        allowed={"client":{("draft","submitted"),("changes_requested","draft"),("submitted","withdrawn")},
                 "reviewer":{("submitted","under_review"),("under_review","approved"),("under_review","changes_requested"),("approved","archived"),("withdrawn","archived")}}
        if (row["status"],status) not in allowed[role]:raise ValueError("Invalid transition")
        if status=="submitted" and self.get(case,token)["missing"]:raise ValueError("Required sample documents missing")
        with self.db:
            self.db.execute("UPDATE cases SET status=? WHERE id=?",(status,case));self.record(case,actor,status)
        return self.get(case,token)
    def history(self,case,token):
        self.allowed(case,token)
        return [dict(r) for r in self.db.execute("SELECT actor,action,timestamp FROM audit WHERE case_id=? ORDER BY id",(case,))]
