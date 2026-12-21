# %% [markdown]
# # Financial client onboarding and document management
# Fictional metadata workflow: scoped access, draft revision, checklist validation, submission, reviewer decisions and audit history.
# %%
from pathlib import Path
import json
import pandas as pd
from workflow import Workflow,REQUIRED
w=Workflow()
client="demo-token-client-a";reviewer="demo-token-reviewer-a"
case="CASE-001"
print(w.create(case,client))
# %% [markdown]
# ## Draft checklist and access checks
# Tokens in this example identify fictional actors only. Document contents are represented by sample hashes; originals and real identifiers are never accepted.
# %%
checks={}
try:w.transition(case,client,"submitted")
except ValueError:checks["incomplete_submission_blocked"]=True
for doc in sorted(REQUIRED):w.put(case,client,doc,"SAMPLE-"+doc)
w.put(case,client,"tax_registration","SAMPLE-tax-revised")
w.remove(case,client,"address_evidence")
w.put(case,client,"address_evidence","SAMPLE-address-replaced")
print(pd.DataFrame(w.get(case,client)["documents"])[["kind","revision"]].to_string(index=False))
for who,label in [("demo-token-client-b","other_client_denied"),("demo-token-reviewer-b","unassigned_reviewer_denied")]:
    try:w.get(case,who)
    except PermissionError:checks[label]=True
# %%
w.transition(case,client,"submitted")
try:w.put(case,client,"tax_registration","SAMPLE-invalid-change")
except PermissionError:checks["submitted_edit_denied"]=True
w.transition(case,reviewer,"under_review")
w.transition(case,reviewer,"changes_requested")
w.transition(case,client,"draft")
w.put(case,client,"tax_registration","SAMPLE-tax-corrected")
w.transition(case,client,"submitted")
w.transition(case,reviewer,"under_review")
w.transition(case,reviewer,"approved")
w.transition(case,reviewer,"archived")
final=w.get(case,reviewer)
assert final["status"]=="archived" and all(checks.values()) and len(checks)==4
print("Access and workflow checks:",checks)
print(pd.DataFrame(w.history(case,reviewer))[["actor","action"]].to_string(index=False))
result={"data":"fictional metadata","final_status":final["status"],"checks":checks,
        "document_revisions":{d["kind"]:d["revision"] for d in final["documents"]},"audit_event_count":len(w.history(case,reviewer))}
Path("example_results.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
