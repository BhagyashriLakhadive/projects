# %% [markdown]
# # Financial MIS: predictive analytics and scenario planning
# Public implementation of a finance decision-support workflow for analysts and business owners, with fictional monthly financial data.
# %%
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd().parent))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from forecasting import scores, calendar_forecast, seasonal_naive, exp_smooth, arima_forecast, backtest, rank, interval_from_errors
from sklearn.linear_model import LinearRegression
rng=np.random.default_rng(19)
# %% [markdown]
# ## Data health check and adjustment log
# Duplicate record keys, missing periods, incomplete records and unusual values are different issues. The raw records remain immutable. This example records a confirmed duplicate and a confirmed missing month; a causal seasonal estimate uses only past months.
# %%
dates=pd.date_range("2019-04-01",periods=72,freq="MS")
t=np.arange(len(dates)); visits=3500+25*t+260*np.sin(t*2*np.pi/12)+rng.normal(0,100,len(t))
marketing=1.5+.012*t+rng.normal(0,.16,len(t))
revenue=4+.006*visits+2.5*marketing+1.8*np.cos(t*2*np.pi/12)+rng.normal(0,1,len(t))
raw=pd.DataFrame({"record_id":np.arange(1,len(t)+1),"month":dates,"visits":visits.round(),"marketing_lakh":marketing,"revenue_lakh":revenue,"complete":True})
raw=raw.drop(index=23);raw=pd.concat([raw,raw.iloc[[5]]],ignore_index=True)
raw.loc[raw.month==dates[37],"revenue_lakh"]*=1.8
raw.loc[raw.month==dates[-1],"complete"]=False
clean=raw.drop_duplicates("record_id").set_index("month").sort_index().reindex(dates)
missing=clean.record_id.isna();incomplete=clean.complete.eq(False)
quality={"duplicate_keys":int(raw.record_id.duplicated().sum()),"missing_months":int(missing.sum()),"incomplete_months":int(incomplete.sum())}
adjustments=[]
for date in clean.index[missing]:
    pos=clean.index.get_loc(date)
    for col in ["visits","marketing_lakh","revenue_lakh"]:clean.loc[date,col]=clean[col].iloc[pos-12]
    adjustments.append({"month":str(date.date()),"action":"seasonal carry-forward","reason":"confirmed unavailable record"})
clean=clean.loc[~incomplete].copy()
# Flag outlier using prior same-month history. Retain it for model comparison unless an analyst confirms data error.
delta=clean.revenue_lakh-clean.revenue_lakh.shift(12)
median=delta.shift(1).rolling(12,min_periods=6).median()
mad=(delta-median).abs().shift(1).rolling(12,min_periods=6).median()
clean["unusual"]=((delta-median).abs()>4*1.4826*mad.clip(lower=.25)).fillna(False)
quality["unusual_observations"]=int(clean.unusual.sum())
print("Data health:",quality);print("Treatment log:",adjustments)
print(clean.loc[clean.unusual,["revenue_lakh","unusual"]].round(2).to_string())
# %% [markdown]
# ## Automatic forecasting model selection
# Eligible methods use a common six-month forecast horizon: mean, naive, seasonal naive, drift, Holt trend, additive Holt-Winters, ARIMA and calendar regression. Validation supports model selection; a final six-month test remains unseen. Seasonal models require at least two cycles.
# %%
y=clean.revenue_lakh.to_numpy();h=6;boundary=len(y)-h
models={"Mean":lambda y,h:np.repeat(np.mean(y),h),"Naive":lambda y,h:np.repeat(y[-1],h),
    "Seasonal naive":lambda y,h:seasonal_naive(y,h,12),
    "Drift":lambda y,h:y[-1]+np.arange(1,h+1)*(y[-1]-y[0])/(len(y)-1),
    "Holt":lambda y,h:exp_smooth(y,h),"Holt-Winters":lambda y,h:exp_smooth(y,h,12),
    "ARIMA":lambda y,h:arima_forecast(y,h,(2,1,1)),
    "Trend + seasonal regression":lambda y,h:calendar_forecast(y,h,12)}
origins=[boundary-18,boundary-12,boundary-6]
bt=backtest(y,models,origins,h);ranking=rank(bt);selected=ranking.iloc[0].model
test_pred=models[selected](y[:boundary],h);test_metrics=scores(y[boundary:],test_pred)
print(ranking.round(3).to_string(index=False));print("Final test:",selected,{k:round(v,3) for k,v in test_metrics.items()})
# %% [markdown]
# ## Business-facing forecast and benchmark
# Conservative/optimistic values are prediction bands, not promises. MAPE is computed only for nonzero actuals. MASE compares mean absolute error with the in-sample seasonal-naive benchmark.
# %%
validation=bt[bt.model==selected];errors=validation.actual-validation.forecast
test_lo,test_hi=interval_from_errors(test_pred,errors,.95)
coverage=float(np.mean((y[boundary:]>=test_lo)&(y[boundary:]<=test_hi)))
mase=test_metrics["MAE"]/np.mean(np.abs(y[:boundary][12:]-y[:boundary][:-12]))
future=models[selected](y,h);lo80,hi80=interval_from_errors(future,errors,.8);lo95,hi95=interval_from_errors(future,errors,.95)
future_date=pd.date_range(clean.index[-1]+pd.offsets.MonthBegin(),periods=h,freq="MS")
table=pd.DataFrame({"base_lakh":future,"conservative_95":lo95,"optimistic_95":hi95,"lower_80":lo80,"upper_80":hi80},index=future_date)
table["mom_growth_pct"]=100*(table.base_lakh/np.r_[y[-1],future[:-1]]-1)
table["yoy_growth_pct"]=100*(future/y[-12:-12+h]-1)
table["financial_quarter"]=[f"Q{((d.month-4)%12)//3+1}" for d in table.index]
print(table.round(2).to_string());print("Holdout MASE:",round(mase,3),"95% empirical coverage:",round(coverage,3))
fig,ax=plt.subplots(figsize=(9,3.8))
ax.plot(clean.index[-24:],y[-24:],label="Historical")
ax.plot(future_date,future,label="Forecast",marker="o")
ax.fill_between(future_date,lo95,hi95,alpha=.13,label="95% band")
ax.fill_between(future_date,lo80,hi80,alpha=.2,label="80% band")
ax.set(ylabel="Revenue (INR lakh)",title="Financial forecast and uncertainty");ax.legend(fontsize=8);fig.tight_layout();plt.show()
# %% [markdown]
# ## Driver-based scenario analysis
# Multiple regression quantifies conditional associations between revenue, visits and marketing; it is not a causal estimate. Calendar terms control for repeating seasonal effects. Scenarios vary inputs while retaining the same forecast month.
# %%
drivers=clean[["visits","marketing_lakh","revenue_lakh"]].copy()
def design(visits,marketing,months):
    return np.column_stack([visits,marketing,np.sin(2*np.pi*months/12),np.cos(2*np.pi*months/12)])
X=design(drivers.visits,drivers.marketing_lakh,drivers.index.month)
model=LinearRegression().fit(X[:boundary],drivers.revenue_lakh.iloc[:boundary])
driver_test=scores(drivers.revenue_lakh.iloc[boundary:],model.predict(X[boundary:]))
model.fit(X,drivers.revenue_lakh)
base_visits=float(drivers.visits.iloc[-3:].mean());base_spend=float(drivers.marketing_lakh.iloc[-3:].mean())
scenario=pd.DataFrame({"case":["Conservative","Base assumptions","Growth case"],"visits":[.95*base_visits,base_visits,1.08*base_visits],"marketing_lakh":[.9*base_spend,base_spend,1.12*base_spend]})
scenario["conditional_revenue_lakh"]=model.predict(design(scenario.visits,scenario.marketing_lakh,np.repeat(future_date[0].month,3)))
print("Correlation matrix (descriptive):\n",drivers.corr().round(2).to_string())
print("Scenario estimates, regression test RMSE:",round(driver_test["RMSE"],2),"lakh")
print(scenario.round(2).to_string(index=False))
# %% [markdown]
# ## Dashboard export
# The offline HTML separates the business forecast from the analyst's data health and model diagnostics.
# %%
import html
fig,ax=plt.subplots(figsize=(8.8,3.4))
ax.plot(clean.index[-24:],y[-24:],color="#1e4164",label="Historical")
ax.plot(future_date,future,color="#b77628",marker="o",label="Forecast")
ax.fill_between(future_date,lo95,hi95,color="#b77628",alpha=.18,label="95% estimated band")
ax.set(ylabel="INR lakh");ax.legend();fig.tight_layout()
import io,base64
buf=io.BytesIO();fig.savefig(buf,format="png",dpi=90);plt.close(fig)
image=base64.b64encode(buf.getvalue()).decode()
dashboard=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Financial MIS | Predictive analytics</title><style>body{{font:15px system-ui,sans-serif;background:#f5f7fa;color:#18314d;margin:0}}main{{max-width:1100px;margin:auto;padding:28px}}section{{background:white;border:1px solid #e0e5ec;border-radius:10px;padding:22px;margin:16px 0;overflow-x:auto}}h1,h2{{margin-top:0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px}}.metric{{padding:16px;background:#edf2f7;border-radius:8px}}strong{{font-size:24px;display:block}}table{{width:100%;border-collapse:collapse}}th,td{{text-align:right;padding:10px;border-bottom:1px solid #e5e7eb}}th:first-child,td:first-child{{text-align:left}}img{{width:100%;max-width:850px}}small{{color:#52647b}}</style><main><h1>Financial MIS · Predictive analytics</h1><small>Fictional monthly revenue · INR lakh · independent implementation</small><section><h2>Business outlook</h2><div class="grid"><div class="metric">Next month<strong>₹{future[0]:.2f}L</strong></div><div class="metric">Estimated range<strong>₹{lo95[0]:.1f}–{hi95[0]:.1f}L</strong></div><div class="metric">Month-on-month<strong>{table.mom_growth_pct.iloc[0]:+.1f}%</strong></div></div><img alt="Historical revenue and forecast range" src="data:image/png;base64,{image}"><h3>Forecast by month</h3>{table.round(2).to_html()}</section><section><h2>Scenario planning</h2><p>Conditional regression estimates; associations are not causal.</p>{scenario.round(2).to_html(index=False)}</section><section><h2>Analyst diagnostics</h2><p>Selected by rolling validation: <b>{html.escape(selected)}</b> · holdout MASE {mase:.2f} · empirical coverage {coverage:.0%}</p><p>Data health: {html.escape(str(quality))}</p>{ranking.round(2).to_html(index=False)}<p>Reported intervals are empirical; few validation origins reduce calibration reliability.</p></section></main></html>"""
Path("dashboard.html").write_text(dashboard)
result={"data":"synthetic","data_health":quality,"model":selected,"test_metrics":test_metrics,"MASE":float(mase),"holdout_95_coverage":coverage,"scenario_estimates":scenario.round(4).to_dict("records")}
Path("example_results.json").write_text(json.dumps(result,indent=2)+"\n")
print("Dashboard exported to dashboard.html")
