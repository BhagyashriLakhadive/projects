"""Synthetic daily SKU demand forecasting; no original client data."""
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

def make_data(n_days=420):
    rng=np.random.default_rng(17)
    dates=pd.date_range("2025-01-01",periods=n_days)
    rows=[]
    for sku, base in [("SKU-A",75),("SKU-B",45),("SKU-C",30)]:
        for i,date in enumerate(dates):
            promo=int(rng.random()<.18)
            price=round(100+5*rng.normal()-8*promo,2)
            units=max(0,round(base+.045*i+8*(date.dayofweek>=5)+14*promo-.4*(price-100)+rng.normal(0,5)))
            rows.append((date,sku,promo,price,units))
    return pd.DataFrame(rows,columns=["date","sku","promo","planned_price","units"]).sort_values(["sku","date"])

def prepare(df):
    df=df.copy()
    grouped=df.groupby("sku").units
    df["lag_1"]=grouped.shift(1)
    df["lag_7"]=grouped.shift(7)
    df["rolling_7"]=grouped.transform(lambda s:s.shift(1).rolling(7).mean())
    df["weekday"]=df.date.dt.dayofweek
    df["day_index"]=(df.date-df.date.min()).dt.days
    return df.dropna().sort_values(["date","sku"]).reset_index(drop=True)

def metrics(y,p):
    return {"rmse_units":round(float(np.sqrt(mean_squared_error(y,p))),3),
            "r_squared":round(float(r2_score(y,p)),3)}

def run():
    df=prepare(make_data())
    dates=df.date.unique()
    split=dates[int(.8*len(dates))]
    train=df[df.date<split]; test=df[df.date>=split]
    features=["sku","promo","planned_price","lag_1","lag_7","rolling_7","weekday","day_index"]
    preprocess=lambda:ColumnTransformer([("sku",OneHotEncoder(handle_unknown="ignore"),["sku"])],remainder="passthrough")
    scores={"seasonal_naive":metrics(test.units,test.lag_7)}
    for label, reg in [("ridge",Ridge(alpha=1)),("random_forest",RandomForestRegressor(n_estimators=100,min_samples_leaf=3,random_state=17,n_jobs=1))]:
        model=make_pipeline(preprocess(),reg)
        model.fit(train[features],train.units)
        scores[label]=metrics(test.units,model.predict(test[features]))
    # A planning illustration, not an optimized inventory policy or a real outcome.
    last=df.groupby("sku").tail(7).groupby("sku").units.mean()
    order_example={sku:{"estimated_3_day_demand":round(float(avg*3),1),
                         "example_on_hand":70,"suggested_order":max(0,int(np.ceil(avg*3+10-70)))}
                   for sku,avg in last.items()}
    return {"data":"simulated","train_rows":len(train),"test_rows":len(test),
            "validation":"chronological holdout; lag features rely on observed prior data",
            "models":scores,"illustrative_inventory_plan":order_example}

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
