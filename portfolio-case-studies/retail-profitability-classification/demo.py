# %% [markdown]
# # Retail transaction profitability classification
# A synthetic reconstruction of a retail classification problem: identify orders at risk of negative contribution margin before completion.
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix,PrecisionRecallDisplay
rng=np.random.default_rng(29)
# %%
n=8000
category=rng.choice(["Furniture","Office","Technology"],n,p=[.34,.39,.27])
region=rng.choice(["North","West","South","East"],n)
segment=rng.choice(["Consumer","Corporate","Small business"],n)
quantity=rng.integers(1,8,n)
unit_price=np.select([category=="Furniture",category=="Technology"],[rng.uniform(50,500,n),rng.uniform(100,700,n)],default=rng.uniform(5,90,n))
discount=rng.choice([0,.05,.10,.20,.30,.40],n,p=[.2,.2,.2,.17,.15,.08])
shipping=np.maximum(1,rng.normal(12,6,n))*(1+1*(category=="Furniture"))
cost_ratio=np.select([category=="Furniture",category=="Technology"],[.72,.66],default=.58)+rng.normal(0,.10,n)
sales=quantity*unit_price*(1-discount)
profit=sales-quantity*unit_price*cost_ratio-shipping
df=pd.DataFrame({"order_date":pd.date_range("2023-01-01",periods=n,freq="2h"),"category":category,"region":region,"segment":segment,
                 "quantity":quantity,"unit_price":unit_price,"discount":discount,"shipping_estimate":shipping,
                 "realized_revenue":sales,"realized_contribution":profit,"loss":(profit<0).astype(int)})
df.loc[rng.choice(n,40,False),"region"]=None
df["region"]=df.region.fillna("Unknown")
assert df.order_date.is_monotonic_increasing and not df.loss.isna().any()
print("Loss prevalence:",round(df.loss.mean(),3));print(df.head(4).round(2).to_string(index=False))
# %% [markdown]
# ## Exploratory analysis and business segmentation
# Realized contribution is used to define the label and retrospective analysis only; it is never included in model inputs.
# %%
summary=df.groupby(["category","segment"]).agg(orders=("loss","size"),loss_rate=("loss","mean"),
                                                revenue=("realized_revenue","sum"),contribution=("realized_contribution","sum"))
print(summary.round(2).to_string())
fig,ax=plt.subplots(figsize=(8,3.5))
df.assign(discount_pct=df.discount*100).groupby(["discount_pct","category"]).loss.mean().unstack().plot(ax=ax,marker="o")
ax.set(title="Observed loss rate by discount and category",ylabel="Loss rate",xlabel="Discount (%)");fig.tight_layout();plt.show()
# %% [markdown]
# ## Modeling and leakage prevention
# Order date creates a chronological 60/20/20 split. Predictors must be available before fulfillment: category, region, segment, quantity, list price, discount and estimated shipping. Preprocessing is fitted on training data only.
# %%
numeric=["quantity","unit_price","discount","shipping_estimate"]
categorical=["category","region","segment"]
features=numeric+categorical
x=df[features]; y=df.loss
a,b=int(n*.6),int(n*.8)
pre=lambda:ColumnTransformer([("num",StandardScaler(),numeric),("categorical",OneHotEncoder(handle_unknown="ignore"),categorical)])
models={"Logistic regression":make_pipeline(pre(),LogisticRegression(max_iter=1000,class_weight="balanced",random_state=5)),
        "Random forest":make_pipeline(pre(),RandomForestClassifier(n_estimators=180,max_depth=11,min_samples_leaf=10,class_weight="balanced",random_state=5,n_jobs=1))}
# False-negative and false-positive cost units are illustrative, not measured financial costs.
fn_cost,fp_cost=4,1
def metric(y,p,threshold):
    pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"accuracy":accuracy_score(y,pred),"precision":precision_score(y,pred,zero_division=0),
            "recall":recall_score(y,pred),"f1":f1_score(y,pred),"roc_auc":roc_auc_score(y,p),
            "average_precision":average_precision_score(y,p),"cost":int(fn*fn_cost+fp*fp_cost),
            "TN":int(tn),"FP":int(fp),"FN":int(fn),"TP":int(tp)}
reports=[];probabilities={}
for name,model in models.items():
    model.fit(x.iloc[:a],y.iloc[:a])
    val=model.predict_proba(x.iloc[a:b])[:,1]
    thresholds=np.linspace(.1,.9,33)
    threshold=min(thresholds,key=lambda t:metric(y.iloc[a:b],val,t)["cost"])
    p=model.predict_proba(x.iloc[b:])[:,1];probabilities[name]=p
    reports.append({"model":name,"threshold":float(threshold),"validation_cost":metric(y.iloc[a:b],val,threshold)["cost"],**metric(y.iloc[b:],p,threshold)})
report=pd.DataFrame(reports).sort_values("validation_cost")
print(report.round(3).to_string(index=False))
# %%
fig,axs=plt.subplots(1,2,figsize=(9,3.8))
for name,p in probabilities.items():PrecisionRecallDisplay.from_predictions(y.iloc[b:],p,name=name,ax=axs[0])
best=report.iloc[0]
cm=np.array([[best.TN,best.FP],[best.FN,best.TP]])
axs[1].imshow(cm,cmap="Blues")
for (i,j),v in np.ndenumerate(cm):axs[1].text(j,i,int(v),ha="center",va="center")
axs[1].set(xticks=[0,1],yticks=[0,1],xticklabels=["OK","Risk"],yticklabels=["OK","Loss"],xlabel="Predicted",ylabel="Actual",title=best.model)
fig.tight_layout();plt.show()
print("Review flagged transactions; evaluate pricing, discounts and estimated logistics cost before fulfillment.")
result={"data":"synthetic","loss_prevalence":float(y.mean()),"selected_model":best.model,
        "holdout_metrics":report.set_index("model").to_dict("index")}
Path("example_results.json").write_text(json.dumps(result,indent=2)+"\n")
