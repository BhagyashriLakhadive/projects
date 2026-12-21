# %% [markdown]
# # Recruitment document understanding and evidence retrieval
# A public offline prototype using wholly fictional profile documents. The workflow organizes evidence for manual review, not automated applicant selection or rejection.
# %%
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from retrieval import INDEX,PROFILES,answer
print("Profiles:",len(PROFILES),"indexed sections:",len(INDEX.chunks))
print(pd.DataFrame([vars(c) for c in INDEX.chunks]).head(5).to_string(index=False))
# %% [markdown]
# ## Document indexing and grounded outputs
# Section IDs preserve source provenance. TF-IDF provides an offline lexical baseline. Each extractive statement points to a source section; similarity reflects retrieval relevance only.
# %%
response=answer("expanding-window validation ARIMA RMSE",k=3,profile_id="P001")
print(json.dumps(response,indent=2))
assert all(e["profile_id"]=="P001" for e in response["evidence"])
empty=answer("underwater archaeology")
assert empty["status"]=="insufficient_evidence" and not empty["evidence"]
# %% [markdown]
# ## Retrieval test set
# Hand-labeled synthetic queries evaluate whether expected evidence appears in the first three results. No personal or demographic attributes are collected, and retrieval metrics are not measures of candidate quality.
# %%
cases=[("ARIMA demand prediction","P001:project"),("document chunking and retrieval","P002:project"),
       ("retail revenue dashboard discount margin","P003:project"),("precision recall ROC AUC","P004:project"),
       ("inventory reports","P001:experience"),("FastAPI embeddings","P002:skills"),
       ("Power BI DAX","P003:skills"),("chronological evaluation transformations","P004:experience")]
rows=[]
for query,expected in cases:
    found=INDEX.retrieve(query,3)
    sources=[r["source"] for r in found]
    position=(sources.index(expected)+1) if expected in sources else None
    rows.append({"query":query,"expected":expected,"rank":position,"hit_at_3":int(position is not None),
                 "reciprocal_rank":1/position if position else 0})
evaluation=pd.DataFrame(rows)
print(evaluation.to_string(index=False))
metrics={"hit_at_3":float(evaluation.hit_at_3.mean()),"MRR_at_3":float(evaluation.reciprocal_rank.mean())}
print(metrics)
fig,ax=plt.subplots(figsize=(7,3));ax.barh(["Hit@3","MRR@3"],list(metrics.values()),color=["#3a7a88","#c68a41"])
ax.set(xlim=(0,1.05),title="Synthetic retrieval evaluation");fig.tight_layout();plt.show()
result={"data":"fictional profiles","profiles":len(PROFILES),"chunks":len(INDEX.chunks),
        "retrieval_metrics":metrics,"no_evidence_status":empty["status"],"example":response}
Path("example_results.json").write_text(json.dumps(result,indent=2)+"\n")
