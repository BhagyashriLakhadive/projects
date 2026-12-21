# %% [markdown]
# # Hybrid stock-price forecasting: LSTM + financial-news sentiment
# This offline experiment uses a fictional price path and simulated sentiment probabilities, not FinBERT outputs. The optional adapter supplies actual FinBERT inference for user-provided headlines.
# %%
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd().parent))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from lstm import LSTM
from forecasting import scores
import json
rng=np.random.default_rng(73)
# %% [markdown]
# ## 1. Two data pipelines and event-time alignment
# Each prediction uses information known at the prior trading-session close. A headline after 16:00 local exchange time belongs to the next available trading session; weekend headlines follow the same rule. Dates here are fictional business sessions, not an exchange holiday calendar.
# %%
sessions=pd.bdate_range("2020-01-02",periods=620)
close_times=sessions+pd.Timedelta(hours=16)
latent=rng.normal(0,.7,len(sessions))
mood=np.tanh(latent)
headlines=pd.DataFrame({"published_at":sessions+pd.to_timedelta(rng.choice([10,14,18,20],len(sessions)),unit="h"),
                        "headline":np.where(mood>.3,"Fictional issuer reports improving demand",
                                   np.where(mood<-.3,"Fictional issuer reports weaker guidance","Fictional issuer releases routine update")),
                        "positive":.45+.40*mood,"negative":.45-.40*mood,"neutral":.10})
def align_news(news,session_closes):
    out=news.copy();idx=session_closes.searchsorted(pd.DatetimeIndex(out.published_at),side="left")
    out=out.loc[idx<len(session_closes)].copy()
    out["session"]=session_closes[idx[idx<len(session_closes)]].normalize()
    out["sentiment"]=out.positive-out.negative
    return out.groupby("session").agg(sentiment=("sentiment","mean"),news_count=("headline","count"))
news=align_news(headlines,close_times).reindex(sessions).fillna(0)
returns=np.zeros(len(sessions))
for i in range(1,len(sessions)):
    returns[i]=.0003+.0015*np.sin(i/17)+.010*news.sentiment.iloc[i-1]+.18*returns[i-1]+rng.normal(0,.004)
close=100*np.exp(np.cumsum(returns))
market=pd.DataFrame({"close":close,"volume":rng.lognormal(13,.25,len(close)),"macro_index":100+np.cumsum(rng.normal(.03,.2,len(close)))},index=sessions).join(news)
market["return_1d"]=market.close.pct_change().fillna(0)
market["volatility_10"]=market.return_1d.rolling(10,min_periods=1).std().fillna(0)
print(headlines.head(4).round(3).to_string(index=False))
print(market.head(4).round(3).to_string())
# %% [markdown]
# ## 2. Chronological windows and train-only normalization
# The target is the next-session closing price. A 60-session window ends at the prior close; the scaler sees only the training segment. Baseline and hybrid receive identical dates and train/validation/test boundaries.
# %%
window=60;train_end=440;val_end=520
target_scaler=MinMaxScaler().fit(market[["close"]].iloc[:train_end])
target=target_scaler.transform(market[["close"]]).ravel()
base_cols=["close","volume","macro_index","return_1d","volatility_10"]
def windows(cols):
    scaler=MinMaxScaler().fit(market[cols].iloc[:train_end])
    x=scaler.transform(market[cols])
    return np.stack([x[i-window:i] for i in range(window,len(x))])
idx=np.arange(window,len(market))
splits={"train":idx<train_end,"validation":(idx>=train_end)&(idx<val_end),"test":idx>=val_end}
base=windows(base_cols); hybrid=windows(base_cols+["sentiment","news_count"])
y=target[idx]
print("Input tensors:",base.shape,hybrid.shape,"partition sizes:",{k:int(v.sum()) for k,v in splits.items()})
# %%
models={};history={};pred_val={};pred_test={}
for name,x in [("LSTM price/volume/macro",base),("LSTM + sentiment",hybrid)]:
    model=LSTM(x.shape[-1],hidden=12,seed=22)
    history[name]=model.fit(x[splits["train"]],y[splits["train"]],epochs=24)
    models[name]=model
    for split,output in [("validation",pred_val),("test",pred_test)]:
        scaled=model.predict(x[splits[split]])
        output[name]=target_scaler.inverse_transform(scaled.reshape(-1,1)).ravel()
# Last close is a strong persistence benchmark.
for split,out in [("validation",pred_val),("test",pred_test)]:
    out["Previous close"]=market.close.to_numpy()[idx[splits[split]]-1]
actual=market.close.to_numpy()[idx[splits["test"]]]
val_actual=market.close.to_numpy()[idx[splits["validation"]]]
val_table=pd.DataFrame([{"model":k,**scores(val_actual,v)} for k,v in pred_val.items()])
test_table=pd.DataFrame([{"model":k,**scores(actual,v)} for k,v in pred_test.items()])
print("Validation\n",val_table.round(4).to_string(index=False))
print("Unseen test\n",test_table.round(4).to_string(index=False))
# %%
fig,axs=plt.subplots(2,1,figsize=(9,5))
for name,loss in history.items(): axs[0].plot(np.arange(1,len(loss)+1),loss,label=name)
axs[0].set(title="Training loss",xlabel="Epoch",ylabel="Scaled price MSE");axs[0].legend(fontsize=8)
test_dates=market.index[idx[splits["test"]]]
axs[1].plot(test_dates,actual,label="Actual",color="black",lw=1.6)
for name,values in pred_test.items(): axs[1].plot(test_dates,values,label=name,lw=1)
axs[1].legend(fontsize=7);axs[1].set(ylabel="Fictional closing price",title="Next-session predictions on unseen dates")
fig.tight_layout();plt.show()
baseline=scores(actual,pred_test["LSTM price/volume/macro"])["MAPE_pct"]
hybrid_error=scores(actual,pred_test["LSTM + sentiment"])["MAPE_pct"]
result={"data":"synthetic; sentiment simulated","lookback_sessions":window,
        "test_metrics":test_table.set_index("model").to_dict("index"),
        "relative_mape_reduction_pct":100*(baseline-hybrid_error)/baseline}
print("Relative MAPE reduction (synthetic experiment; negative means worse):",round(result["relative_mape_reduction_pct"],2))
Path("example_results.json").write_text(json.dumps(result,indent=2)+"\n")
