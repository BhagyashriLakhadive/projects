# %% [markdown]
# # Demand forecasting and inventory planning
# Independent reproducible implementation of a multi-model demand forecasting workflow with synthetic sales and promotion data.
# %%
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd().parent))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from forecasting import scores, seasonal_naive, calendar_matrix, arima_forecast, backtest, rank, seasonal_components
from lstm import LSTM
from sklearn.preprocessing import MinMaxScaler
rng=np.random.default_rng(42)
# %% [markdown]
# ## Business problem and data contract
# Demand forecasting supports replenishment decisions: overstock increases holding/waste risk while understock loses sales. Sales are a proxy for demand only if availability is adequate. The simulated data assumes no stockouts.
# %%
dates=pd.date_range("2023-01-01",periods=420)
t=np.arange(len(dates))
promo=(rng.random(len(t))<.16).astype(int)
price=25-3*promo+rng.normal(0,.3,len(t))
demand=np.maximum(1,np.round(75+.12*t+12*np.sin(2*np.pi*t/7)+8*np.sin(2*np.pi*t/30)+24*promo-2*(price-25)+rng.normal(0,7,len(t))))
df=pd.DataFrame({"date":dates,"units":demand,"promotion":promo,"price":price}).set_index("date")
assert df.index.is_unique and df.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()
print(df.describe().round(2).to_string())
# %%
components=seasonal_components(df.units,7)
fig,axs=plt.subplots(3,1,figsize=(9,5),sharex=True)
for ax,col in zip(axs,["observed","trend","remainder"]): ax.plot(dates,components[col]);ax.set_ylabel(col)
fig.suptitle("Demand decomposition, 7-day cycle");fig.tight_layout();plt.show()
print(df.groupby("promotion").units.agg(["count","mean","std"]).round(2).to_string())
# %% [markdown]
# ## Model candidates
# ARIMA captures serial dynamics; additive Fourier regression represents calendar seasonality and known promotions; VAR jointly models demand and price; LSTM learns nonlinear sequential relationships. Future promotions are treated as planned, not observed future sales. The additive model is not Prophet; Prophet can be tested separately on the same split.
# %%
y=df.units.to_numpy()
def regression(history,h):
    n=len(history)
    features=np.column_stack([calendar_matrix(t[:n+h],7),np.sin(2*np.pi*t[:n+h]/30),np.cos(2*np.pi*t[:n+h]/30),promo[:n+h]])
    model=Ridge(alpha=2).fit(features[:n],history)
    return model.predict(features[n:])
def var_model(history,h):
    n=len(history);series=np.column_stack([history,price[:n]])
    mean=series.mean(0);scale=series.std(0);z=(series-mean)/scale
    x=np.column_stack([z[1:-1],z[:-2]]);target=z[2:]
    model=Ridge(alpha=.8).fit(x,target);out=list(z)
    for _ in range(h): out.append(model.predict(np.r_[out[-1],out[-2]].reshape(1,-1))[0])
    return np.asarray(out[-h:])[:,0]*scale[0]+mean[0]
def lstm_model(history,h):
    scaler=MinMaxScaler().fit(np.asarray(history).reshape(-1,1))
    z=scaler.transform(np.asarray(history).reshape(-1,1)).ravel()
    lookback=21
    x=np.stack([z[i-lookback:i,None] for i in range(lookback,len(z))]);target=z[lookback:]
    model=LSTM(1,hidden=8,seed=11);model.fit(x,target,epochs=14)
    out=list(z)
    for _ in range(h):out.append(float(model.predict(np.array(out[-lookback:]).reshape(1,lookback,1))[0]))
    return scaler.inverse_transform(np.asarray(out[-h:]).reshape(-1,1)).ravel()
models={"Seasonal naive":lambda y,h:seasonal_naive(y,h,7),"ARIMA":lambda y,h:arima_forecast(y,h,(2,1,1)),
        "Calendar + promotion regression":regression,"VAR":var_model,"LSTM":lstm_model}
# %% [markdown]
# ## Rolling-origin assessment and ensemble
# Validation origins are separate from the final 28-day holdout. Model blend weights are inverse validation RMSE squared, not fitted to test observations. RMSE measures error in units; R² is computed on observed unseen values, and can be negative.
# %%
cut=len(y)-28
bt=backtest(y,models,[cut-84,cut-56,cut-28],28)
ranking=rank(bt)
weights=1/ranking.set_index("model").RMSE.clip(lower=1e-6)**2
weights/=weights.sum()
print(ranking.round(3).to_string(index=False));print("\nEnsemble weights\n",weights.round(3).to_string())
# %%
predictions={name:np.maximum(0,method(y[:cut],28)) for name,method in models.items()}
predictions["Ensemble"]=sum(weights[k]*p for k,p in predictions.items())
test=y[cut:]
report=pd.DataFrame([{"model":k,**scores(test,p)} for k,p in predictions.items()]).sort_values("RMSE")
print(report.round(3).to_string(index=False))
fig,ax=plt.subplots(figsize=(9,3.6));ax.plot(dates[cut-35:],y[cut-35:],label="Actual",c="black")
for k in ["Seasonal naive","Calendar + promotion regression","Ensemble"]:ax.plot(dates[cut:],predictions[k],label=k)
ax.set(title="28-day holdout: demand forecasts",ylabel="Units");ax.legend(fontsize=8);fig.tight_layout();plt.show()
# %% [markdown]
# ## From forecast to inventory
# Illustrative reorder quantity for a seven-day lead-time demand window plus empirical safety stock, less inventory position. These are planning estimates, not verified waste or revenue changes. Actual service levels require stockout, replenishment and shelf-life histories.
# %%
blend=predictions["Ensemble"]
errors=bt.pivot_table(index=["origin","step"],columns="model",values="forecast").dot(weights)
actual=bt.drop_duplicates(["origin","step"]).set_index(["origin","step"]).actual
lead_errors=(actual-errors).groupby(level="origin").apply(lambda s:s.iloc[:7].sum())
safety=max(0,float(np.quantile(lead_errors,.9)))
inventory_position=580
reorder=max(0,float(blend[:7].sum()+safety-inventory_position))
print(f"Expected 7-day demand: {blend[:7].sum():.0f} units | safety stock: {safety:.0f} | suggested order: {reorder:.0f}")
result={"data":"synthetic","holdout_metrics":report.set_index("model").to_dict("index"),
        "ensemble_weights":weights.to_dict(),"illustrative_reorder_units":int(np.ceil(reorder))}
Path("example_results.json").write_text(json.dumps(result,indent=2)+"\n")
