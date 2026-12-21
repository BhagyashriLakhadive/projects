"""Synthetic, pre-transaction loss-risk classification, with no target leakage."""
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix

def make_data(n=5000):
    rng=np.random.default_rng(33)
    cat=rng.choice(["home","fashion","electronics"],n)
    channel=rng.choice(["online","store"],n)
    price=rng.uniform(40,350,n)
    qty=rng.integers(1,5,n)
    discount=rng.uniform(0,.45,n)
    distance=rng.uniform(0,50,n)
    # Realized costs/returns are deliberately excluded from input features.
    cost_ratio=np.where(cat=="electronics",.79,np.where(cat=="fashion",.58,.66))
    actual_cost=price*cost_ratio*qty*rng.lognormal(0,.15,n)
    return_loss=(rng.random(n)<np.where(channel=="online",.16,.08))*price*.6
    realized_margin=price*qty*(1-discount)-actual_cost-distance*.8-return_loss
    return pd.DataFrame({"category":cat,"channel":channel,"planned_unit_price":price,
                         "quantity":qty,"discount_rate":discount,"distance_km":distance,
                         "loss_making":(realized_margin<0).astype(int)})

def measure(y,p,prob):
    return {"accuracy":round(float(accuracy_score(y,p)),3),
            "balanced_accuracy":round(float(balanced_accuracy_score(y,p)),3),
            "precision_loss":round(float(precision_score(y,p,zero_division=0)),3),
            "recall_loss":round(float(recall_score(y,p,zero_division=0)),3),
            "f1_loss":round(float(f1_score(y,p,zero_division=0)),3),
            "roc_auc":round(float(roc_auc_score(y,prob)),3),
            "confusion_matrix":confusion_matrix(y,p,labels=[0,1]).tolist()}

def run():
    df=make_data()
    X=df.drop(columns=["loss_making"]);y=df.loss_making
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=33,stratify=y)
    cats=["category","channel"];nums=[c for c in X.columns if c not in cats]
    prep=lambda:ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cats),("num",StandardScaler(),nums)])
    result={}
    for name,clf in [("majority_baseline",DummyClassifier(strategy="most_frequent")),
                     ("logistic_regression",LogisticRegression(max_iter=1000)),
                     ("random_forest",RandomForestClassifier(n_estimators=100,min_samples_leaf=4,random_state=33,n_jobs=1))]:
        model=make_pipeline(prep(),clf)
        model.fit(Xtr,ytr)
        result[name]=measure(yte,model.predict(Xte),model.predict_proba(Xte)[:,1])
    return {"data":"simulated","train_rows":len(ytr),"test_rows":len(yte),
            "loss_rate":round(float(y.mean()),3),"positive_class":"loss-making",
            "confusion_matrix_order":["non-loss","loss"],"models":result}

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
