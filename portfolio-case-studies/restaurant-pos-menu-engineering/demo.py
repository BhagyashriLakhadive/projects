# %% [markdown]
# # Restaurant POS performance, menu engineering & sales forecasting
# Public reconstruction of the YKS analytical workflow using fictional restaurant transactions.
# %% 
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd().parent))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from forecasting import scores, seasonal_naive, calendar_forecast, arima_forecast, backtest, rank, interval_from_errors, seasonal_components
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from scipy.stats import mannwhitneyu
import json
rng=np.random.default_rng(2024)
# %% [markdown]
# ## 1. POS ingestion and data quality
# Transaction identifiers are line-level keys. Product labels are standardized against a menu master; invalid prices and quantities are rejected rather than silently imputed. The sample includes duplicate records, inconsistent labels and missing costs.
# %%
menu=pd.DataFrame({
    "item":["Rice Bowl","Ramen","Dumplings","Noodles","Tea","Salad","Tempura","Dessert"],
    "category":["Main","Main","Starter","Main","Drink","Starter","Starter","Dessert"],
    "price":[290,340,220,260,110,240,310,180],
    "unit_cost":[115,220,80,102,32,143,155,65],
    "probability":[.21,.21,.16,.13,.12,.065,.065,.04]})
dates=pd.date_range("2023-01-01","2024-03-31")
rows=[]
for day, date in enumerate(dates):
    count=rng.poisson(62+day*.035+19*(date.dayofweek>=4)+8*np.sin(day*2*np.pi/365))
    items=rng.choice(menu.item,size=count,p=menu.probability)
    hours=rng.choice([11,12,13,14,18,19,20,21],size=count,p=[.04,.14,.17,.08,.08,.18,.22,.09])
    for item,hour in zip(items,hours):
        rows.append((len(rows)+1,date+pd.Timedelta(hours=int(hour)),item,int(rng.choice([1,2,3],p=[.85,.12,.03])),float(rng.choice([0,.10,.15],p=[.8,.15,.05]))))
raw=pd.DataFrame(rows,columns=["line_id","timestamp","item","quantity","discount"])
raw=raw.merge(menu.drop(columns="probability"),on="item",validate="many_to_one")
ramen_rows=raw.index[raw.item.eq("Ramen")]
raw.loc[rng.choice(ramen_rows,100,False),"item"]=" ramen "
raw.loc[rng.choice(raw.index,45,False),"unit_cost"]=np.nan
raw=pd.concat([raw,raw.sample(40,random_state=3)],ignore_index=True)
print("Incoming rows:",len(raw),"duplicate keys:",raw.line_id.duplicated().sum(),
      "missing food costs:",raw.unit_cost.isna().sum())
# %%
clean=raw.drop_duplicates("line_id").copy()
clean["item"]=clean.item.str.strip().str.casefold()
master=menu.assign(item=menu.item.str.casefold()).set_index("item")
# Use authoritative menu price and food cost for this fictional fixed-price dataset.
for col in ["category","price","unit_cost"]:
    clean[col]=clean.item.map(master[col])
valid=clean.timestamp.notna() & clean.quantity.gt(0) & clean.price.notna() & clean.unit_cost.notna() & clean.discount.between(0,1)
rejected=clean.loc[~valid].copy()
clean=clean.loc[valid].copy()
clean["net_revenue"]=clean.price*clean.quantity*(1-clean.discount)
clean["food_cost"]=clean.unit_cost*clean.quantity
clean["contribution"]=clean.net_revenue-clean.food_cost
clean["date"]=clean.timestamp.dt.normalize()
clean["hour"]=clean.timestamp.dt.hour
assert clean.line_id.is_unique and clean[["net_revenue","food_cost"]].notna().all().all()
print(clean[["item","quantity","net_revenue","food_cost","contribution"]].head().to_string(index=False))
# %% [markdown]
# ## 2. Menu engineering and POS exploratory analysis
# Popularity is measured by units sold within the menu; contribution margin per unit uses realized revenue after discounts less estimated ingredient cost. The popularity cutoff is 70% of equal-share expectation; the margin cutoff is weighted mean contribution per unit. This is not net profit (rent and labor excluded).
# %%
items=clean.groupby("item").agg(units=("quantity","sum"),revenue=("net_revenue","sum"),food_cost=("food_cost","sum"),contribution=("contribution","sum")).reset_index()
items["popularity_pct"]=100*items.units/items.units.sum()
items["margin_per_unit"]=items.contribution/items.units
pop_cut=70/len(items); margin_cut=items.contribution.sum()/items.units.sum()
popular=items.popularity_pct.ge(pop_cut);profitable=items.margin_per_unit.ge(margin_cut)
items["quadrant"]=np.select([popular&profitable,popular&~profitable,~popular&profitable],
                           ["Star","Plowhorse","Puzzle"],default="Dog")
actions={"Star":"Maintain availability and quality","Plowhorse":"Review ingredient cost and portion controls",
         "Puzzle":"Test targeted visibility and promotion","Dog":"Review menu fit and demand before delisting"}
items["decision"]=items.quadrant.map(actions)
print(items[["item","popularity_pct","margin_per_unit","quadrant","decision"]].round(2).to_string(index=False))
fig,ax=plt.subplots(figsize=(7,4))
for q,g in items.groupby("quadrant"):
    ax.scatter(g.popularity_pct,g.margin_per_unit,label=q,s=55)
    for row in g.itertuples(): ax.annotate(row.item,(row.popularity_pct,row.margin_per_unit),xytext=(4,4),textcoords="offset points",fontsize=8)
ax.axvline(pop_cut,ls="--",c="gray");ax.axhline(margin_cut,ls="--",c="gray")
ax.set(xlabel="Share of units sold (%)",ylabel="Contribution per unit (INR)",title="Menu engineering matrix");ax.legend(fontsize=8);fig.tight_layout();plt.show()
# %% [markdown]
# ## Menu price sensitivity
# A 5% increase in the effective selling price is assessed against an illustrative 0%, 5%, or 10% fall in unit volume. This is a contribution sensitivity analysis, not an estimated demand elasticity or optimized price recommendation.
# %%
sensitivity=[]
for row in items.itertuples():
    realized_price=row.revenue/row.units
    cost=row.food_cost/row.units
    for loss in [0,.05,.10]:
        proposed=(realized_price*1.05-cost)*row.units*(1-loss)
        sensitivity.append({"item":row.item,"volume_decline_pct":100*loss,
                            "contribution_change_pct":100*(proposed/row.contribution-1) if row.contribution>0 else np.nan})
sensitivity=pd.DataFrame(sensitivity)
print(sensitivity.pivot(index="item",columns="volume_decline_pct",values="contribution_change_pct").round(2).to_string())
# %%
daily=clean.groupby("date").net_revenue.sum().reindex(dates)
assert daily.notna().all()
hourly=clean.groupby("hour").net_revenue.sum()
weekday=daily.groupby(daily.index.dayofweek).mean()
fig,axs=plt.subplots(1,2,figsize=(9,3))
hourly.plot.bar(ax=axs[0],title="Revenue by hour",color="#497a92");weekday.plot.bar(ax=axs[1],title="Mean daily revenue by weekday",color="#d9925b")
for ax in axs: ax.set_ylabel("INR")
fig.tight_layout();plt.show()
weekend=daily[daily.index.dayofweek>=5];weekday_values=daily[daily.index.dayofweek<5]
u,p=mannwhitneyu(weekend,weekday_values,alternative="two-sided")
print(f"Weekend mean INR {weekend.mean():,.0f}; weekday mean INR {weekday_values.mean():,.0f}; Mann-Whitney p={p:.4g} (descriptive; serial dependence may invalidate independence).")
# %% [markdown]
# ## 3. Forecast experiment
# The chronological holdout is 28 days. Expanding 28-day validation windows are used to select an ARIMA order or alternative model. The forest uses only future-known calendar features. Daily totals form an independent forecasting dataset; menu-level analysis remains at line-item grain.
# %%
y=daily.to_numpy()
def fit_calendar_model(y,h,model):
    t=np.arange(len(y)+h)
    x=np.column_stack([t, t%7,np.sin(t*2*np.pi/365),np.cos(t*2*np.pi/365)])
    model.fit(x[:len(y)],y)
    return model.predict(x[len(y):])
models={"Seasonal naive":lambda y,h:seasonal_naive(y,h,7),
        "Calendar ridge":lambda y,h:calendar_forecast(y,h,7),
        "Linear regression":lambda y,h:fit_calendar_model(y,h,LinearRegression()),
        "Decision tree":lambda y,h:fit_calendar_model(y,h,DecisionTreeRegressor(max_depth=5,min_samples_leaf=5,random_state=8)),
        "Random forest":lambda y,h:fit_calendar_model(y,h,RandomForestRegressor(n_estimators=70,min_samples_leaf=4,random_state=8,n_jobs=1)),
        "ARIMA(1,0,1)":lambda y,h:arima_forecast(y,h,(1,0,1)),
        "ARIMA(2,1,1)":lambda y,h:arima_forecast(y,h,(2,1,1))}
boundary=len(y)-28
bt=backtest(y,models,[boundary-84,boundary-56,boundary-28],28)
ranking=rank(bt); print(ranking.round(3).to_string(index=False))
best=ranking.iloc[0].model
test=y[boundary:];pred=models[best](y[:boundary],len(test))
test_metrics=scores(test,pred)
print("Selected:",best,"Holdout metrics:",{k:round(v,3) for k,v in test_metrics.items()})
# %%
# Validation residuals are summarized by forecast horizon; the 95% band is empirical.
res=bt.loc[bt.model==best].assign(error=lambda d:d.actual-d.forecast)
lo,hi=interval_from_errors(pred,res.error,.95)
future=models[best](y,91); future_lo,future_hi=interval_from_errors(future,res.error,.95)
future_idx=pd.date_range(dates[-1]+pd.Timedelta(days=1),periods=91)
fig,axs=plt.subplots(2,1,figsize=(9,5))
axs[0].plot(dates[boundary-42:],y[boundary-42:],label="Actual")
axs[0].plot(dates[boundary:],pred,label="Holdout prediction")
axs[0].fill_between(dates[boundary:],lo,hi,alpha=.18,label="Empirical 95% band")
axs[0].legend(fontsize=8);axs[0].set_ylabel("Daily INR")
axs[1].plot(test-pred,marker=".",lw=1);axs[1].axhline(0,color="gray");axs[1].set(title="Holdout residuals",xlabel="Day",ylabel="INR")
fig.tight_layout();plt.show()
forecast=pd.DataFrame({"forecast":future,"lower":np.maximum(0,future_lo),"upper":future_hi},index=future_idx)
print("Forecasted monthly revenue (point totals):")
print(forecast.forecast.resample("MS").sum().round().to_string())
# %% 
result={"data":"synthetic","transactions":int(len(clean)),"duplicates_removed":int(raw.line_id.duplicated().sum()),"rejected":len(rejected),
        "selected_model":best,"test_metrics":test_metrics,"menu_quadrants":items.quadrant.value_counts().to_dict(),
        "holdout_band_coverage":float(np.mean((test>=lo)&(test<=hi)))}
Path("example_results.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
