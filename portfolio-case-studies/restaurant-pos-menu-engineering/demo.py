"""Reproducible restaurant analytics on synthetic POS transaction lines."""
import json
import numpy as np
import pandas as pd
from pathlib import Path

def make_data(n=4800):
    rng=np.random.default_rng(44)
    items=pd.DataFrame({"item":["I01","I02","I03","I04","I05","I06","I07","I08"],
                        "category":["Main","Main","Starter","Starter","Beverage","Beverage","Dessert","Dessert"],
                        "unit_price":[260,330,140,170,95,110,125,160],
                        "unit_cost":[95,145,48,95,25,70,78,55]})
    sample=rng.choice(len(items),size=n,p=[.18,.13,.15,.09,.19,.11,.07,.08])
    df=items.iloc[sample].reset_index(drop=True)
    df["invoice_id"]=[f"INV-{i:05d}" for i in range(n)]
    df["timestamp"]=pd.Timestamp("2025-01-01")+pd.to_timedelta(rng.integers(0,180,n),unit="D")+pd.to_timedelta(rng.choice([12,13,14,15,18,19,20,21],size=n,p=[.06,.10,.12,.08,.06,.13,.23,.22]),unit="h")
    df["quantity"]=rng.integers(1,4,n)
    df["discount_rate"]=rng.choice([0,.05,.1,.2],n,p=[.7,.15,.1,.05])
    return df

def calculate(df):
    df=df.copy()
    df["gross_revenue"]=df.unit_price*df.quantity
    df["discount"]=df.gross_revenue*df.discount_rate
    df["net_revenue"]=df.gross_revenue-df.discount
    df["estimated_contribution"]=df.net_revenue-df.unit_cost*df.quantity
    df["hour"]=df.timestamp.dt.hour
    df["weekday"]=df.timestamp.dt.day_name()
    menu=df.groupby(["item","category"],as_index=False).agg(units=("quantity","sum"),net_revenue=("net_revenue","sum"),estimated_contribution=("estimated_contribution","sum"))
    menu["unit_contribution"]=menu.estimated_contribution/menu.units
    popularity_threshold=.7*menu.units.mean()
    margin_threshold=menu.estimated_contribution.sum()/menu.units.sum()
    high_pop=menu.units>=popularity_threshold
    high_margin=menu.unit_contribution>=margin_threshold
    menu["menu_class"]=np.select([high_pop&high_margin,high_pop&~high_margin,~high_pop&high_margin],["Star","Plowhorse","Puzzle"],default="Dog")
    return df,menu

def run():
    tx,menu=calculate(make_data())
    breakdown=menu.menu_class.value_counts().to_dict()
    return {"data":"simulated","transaction_lines":len(tx),"invoices":tx.invoice_id.nunique(),
            "net_revenue":round(float(tx.net_revenue.sum()),2),
            "estimated_contribution":round(float(tx.estimated_contribution.sum()),2),
            "discount_total":round(float(tx.discount.sum()),2),
            "avg_invoice_value":round(float(tx.net_revenue.sum()/tx.invoice_id.nunique()),2),
            "peak_hour_by_quantity":int(tx.groupby("hour").quantity.sum().idxmax()),
            "top_category_by_revenue":tx.groupby("category").net_revenue.sum().idxmax(),
            "menu_classes":{str(k):int(v) for k,v in breakdown.items()}}

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
