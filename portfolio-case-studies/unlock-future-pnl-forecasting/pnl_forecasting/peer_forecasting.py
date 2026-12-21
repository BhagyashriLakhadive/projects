"""Sparse-history company forecasting: peer shrinkage and pooled panel regression."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .financials import DRIVERS, LINES, KEY_LINES, NONNEGATIVE, prepare_forecast, coherence_error
from .ingestion import normalize_filings, annualize
from .synthetic import COHORTS, make_private_payload

METHODS = ["flat_baseline","peer_shrinkage","pooled_ridge"]
RATIO_LINES = [line for line in DRIVERS if line != "revenue"]
ORIGIN = 2024


def ratio_matrix(financials):
    return financials[RATIO_LINES].div(financials.revenue.clip(lower=1e-6),axis=0)


def usable_size(meta):
    value=meta.get("employees")
    return value is not None and np.isfinite(value) and value>0


def feature_row(meta, history, origin):
    """Only metadata and actually available statements as of the origin."""
    n=len(history)
    result={"industry":str(meta.get("industry","Unknown")),
            "log_employees":np.log1p(meta["employees"]) if usable_size(meta) else np.nan,
            "age":float(meta.get("age",np.nan)),
            "history_count":n,"log_last_revenue":np.nan,"recency_years":np.nan,
            "annualized_growth":np.nan,**{f"last_{k}_ratio":np.nan for k in RATIO_LINES}}
    if n:
        last=history.iloc[-1]
        result["log_last_revenue"]=np.log1p(last.revenue)
        result["recency_years"]=origin-int(history.index[-1])
        for k in RATIO_LINES:
            result[f"last_{k}_ratio"]=last[k]/max(last.revenue,1e-6)
    if n>=2:
        span=int(history.index[-1]-history.index[-2])
        if span>0 and history.revenue.iloc[-2]>0 and history.revenue.iloc[-1]>0:
            result["annualized_growth"]=np.log(history.revenue.iloc[-1]/history.revenue.iloc[-2])/span
    return result


class PeerIndex:
    """K-means over observable company descriptors, with minimum-size peer fallbacks."""
    def __init__(self,panel,metadata,donor_ids,origin=ORIGIN,min_peers=10):
        self.origin=origin;self.min_peers=min_peers
        self.meta=metadata.xs(origin,level="year").loc[donor_ids].copy()
        assert self.meta.employees.gt(0).all()
        self.meta["log_employees"]=np.log1p(self.meta.employees)
        self.transformer=ColumnTransformer([
            ("industry",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["industry"]),
            ("numeric",StandardScaler(),["log_employees","age"])
        ])
        x=self.transformer.fit_transform(self.meta)
        candidates=[]
        for k in (4,6,8,10):
            model=KMeans(n_clusters=k,random_state=21,n_init=10).fit(x)
            counts=np.bincount(model.labels_,minlength=k)
            score=silhouette_score(x,model.labels_)
            candidates.append((k,score,int(counts.min()),model))
        self.cluster_diagnostics=pd.DataFrame([{"k":k,"silhouette":score,"smallest_cluster":count} for k,score,count,_ in candidates])
        eligible=[a for a in candidates if a[2]>=min_peers]
        if not eligible:
            raise ValueError("No cluster configuration met minimum peer size.")
        self.k,self.silhouette,_,self.model=max(eligible,key=lambda a:a[1])
        self.meta["cluster"]=self.model.labels_
        recent=panel.xs(origin,level="year").loc[donor_ids]
        previous=panel.xs(origin-1,level="year").loc[donor_ids]
        self.meta["log_growth"]=np.log(recent.revenue/previous.revenue)
        self.meta["productivity"]=recent.revenue/self.meta.employees
        for line in RATIO_LINES:
            self.meta[f"{line}_ratio"]=recent[line]/recent.revenue
        self.numeric_stats=["log_growth","productivity"]+[f"{k}_ratio" for k in RATIO_LINES]

    def peers(self,meta,history):
        if not usable_size(meta):
            raise ValueError("No size metadata available for peer assignment.")
        x=pd.DataFrame([{"industry":meta["industry"],"log_employees":np.log1p(meta["employees"]),"age":meta["age"]}])
        cluster=int(self.model.predict(self.transformer.transform(x))[0])
        same_industry=self.meta.industry.eq(meta["industry"])
        same_cluster=self.meta.cluster.eq(cluster)
        filters=[("cluster_and_industry",same_cluster&same_industry),
                 ("industry_fallback",same_industry),("cluster_fallback",same_cluster),
                 ("global_fallback",pd.Series(True,index=self.meta.index))]
        for label,mask in filters:
            subset=self.meta.loc[mask]
            if len(subset)>=self.min_peers:
                # Refine the metadata cluster/industry pool by observed financial
                # behavior when valid history exists. Use robust train-peer scaling;
                # never infer financial ratios for a zero-history company.
                if len(history) and history.revenue.iloc[-1]>0:
                    last=history.iloc[-1]
                    behavior={f"{line}_ratio":float(last[line]/last.revenue) for line in RATIO_LINES}
                    growth=feature_row(meta,history,self.origin)["annualized_growth"]
                    if np.isfinite(growth):
                        behavior["log_growth"]=growth
                    cols=list(behavior)
                    values=subset[cols]
                    center=values.median()
                    spread=(values-center).abs().median().clip(lower=.005)
                    distance=((values-pd.Series(behavior))/spread).pow(2).mean(axis=1)
                    keep=min(len(subset),max(self.min_peers,int(np.ceil(len(subset)*.6))))
                    subset=subset.loc[distance.nsmallest(keep).index]
                    label += "+observed_financial_neighbors"
                return subset[self.numeric_stats].median(),len(subset),cluster,label
        raise ValueError("No eligible peer pool.")

    def predict(self,meta,history,method):
        # A history anchor can suffice even if metadata is missing, but this prototype's
        # clustered path needs size; unsupported snapshots are routed to review.
        if not usable_size(meta):
            raise ValueError("Missing size predictor; peer route unsupported.")
        stats,count,cluster,source=self.peers(meta,history)
        n=len(history)
        if n:
            last=history.iloc[-1]
            base=float(last.revenue)
            recency=ORIGIN-int(history.index[-1])
        else:
            base=float(meta["employees"]*stats.productivity)
            recency=0
        ratios=np.asarray([stats[f"{k}_ratio"] for k in RATIO_LINES],dtype=float)
        if method=="flat_baseline":
            growth=0.0
            if n:
                ratios=history.iloc[-1][RATIO_LINES].to_numpy(dtype=float)/max(base,1e-6)
        elif method=="peer_shrinkage":
            growth=float(stats.log_growth)
            if n>=2:
                recent_growth=feature_row(meta,history,ORIGIN)["annualized_growth"]
                if np.isfinite(recent_growth):
                    # Heuristic sample-size shrinkage, not a fitted Bayesian posterior.
                    weight=(n-1)/(n-1+3)
                    growth=weight*recent_growth+(1-weight)*growth
            if n:
                ratio_weight=n/(n+3)
                own=history.iloc[-1][RATIO_LINES].to_numpy(dtype=float)/max(base,1e-6)
                ratios=ratio_weight*own+(1-ratio_weight)*ratios
            growth=float(np.clip(growth,-.4,.45))
        else:
            raise ValueError(method)
        rows=[]
        for h in (1,2):
            rev=base*np.exp(growth*(h+recency))
            rows.append({"revenue":rev,**dict(zip(RATIO_LINES,rev*ratios))})
        result=prepare_forecast(pd.DataFrame(rows))
        return result,{"peer_count":count,"cluster":cluster,"peer_source":source,
                       "anchor":"latest_observed_revenue" if n else "peer_revenue_per_employee"}


class PooledRidge:
    """Direct multi-horizon regression fitted to historical sparse donor snapshots."""
    def __init__(self):
        self.models={}

    def fit(self,panel,metadata,donor_ids):
        xrows=[]; targets={1:[],2:[]}
        # All labels end <= 2024. Origins are 2018–2022, disjoint from held-out firms.
        for cid in donor_ids:
            company=panel.loc[cid]
            for year in range(2018,2023):
                m=metadata.loc[(cid,year)].to_dict()
                for n in (0,1,2,4):
                    history=company.loc[:year].tail(n) if n else company.iloc[:0]
                    xrows.append(feature_row(m,history,year))
                    for horizon in (1,2):
                        target=company.loc[year+horizon]
                        targets[horizon].append([np.log1p(target.revenue)]+
                            [target[k]/max(target.revenue,1e-6) for k in RATIO_LINES])
        x=pd.DataFrame(xrows)
        num=[c for c in x if c!="industry"]
        self.training_examples=len(x)
        for horizon in (1,2):
            prep=ColumnTransformer([
                ("numeric",Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True)),
                                    ("scaler",StandardScaler())]),num),
                ("industry",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["industry"]),
            ])
            self.models[horizon]=Pipeline([("preprocessing",prep),("regression",Ridge(alpha=15.0))])
            self.models[horizon].fit(x,np.asarray(targets[horizon]))
        return self

    def predict(self,meta,history):
        x=pd.DataFrame([feature_row(meta,history,ORIGIN)])
        rows=[]
        for horizon in (1,2):
            result=self.models[horizon].predict(x)[0]
            rev=max(0.0,float(np.expm1(result[0])))
            if not np.isfinite(rev):
                raise ValueError("nonfinite pooled prediction")
            rows.append({"revenue":rev,**dict(zip(RATIO_LINES,rev*result[1:]))})
        return prepare_forecast(pd.DataFrame(rows)),{"anchor":"metadata_and_observed_history" if len(history) else "metadata_only"}


def make_cohort_assignments(ids):
    return {cid:COHORTS[i%len(COHORTS)] for i,cid in enumerate(ids)}


def batch_predict(ids,panel,metadata,peer,pooled,partition):
    assignments=make_cohort_assignments(ids)
    results, audits, payloads=[],[],[]
    for cid in ids:
        cohort=assignments[cid]
        payload=make_private_payload(cid,panel,metadata,cohort,ORIGIN)
        payloads.append(payload)
        normalized,issues=normalize_filings(payload,"2025-03-31")
        history,annual_issues=annualize(normalized)
        n=len(history)
        entry={"company_id":cid,"partition":partition,"cohort":cohort,"observed_annual_periods":n,
               "reported_quarters":int((normalized.frequency=="quarterly").sum()) if len(normalized) else 0,
               "quality_notes":"; ".join(d["reason"] for d in issues+annual_issues)}
        if n==0 and not usable_size(payload):
            audits.append({**entry,"status":"abstained","reason":"No financial history and no independently observed size anchor"})
            continue
        # Both models use only cut-off metadata/observed history. Future panel access
        # occurs here solely for independent scoring after producing predictions.
        try:
            forecasts={}
            for method in METHODS:
                if method=="pooled_ridge":
                    pred,details=pooled.predict(payload,history)
                else:
                    pred,details=peer.predict(payload,history,method)
                assert coherence_error(pred)<1e-8
                forecasts[method]=(pred,details)
            audits.append({**entry,"status":"forecasted","reason":"eligible observable anchor",
                           "peer_count":forecasts["peer_shrinkage"][1].get("peer_count"),
                           "peer_source":forecasts["peer_shrinkage"][1].get("peer_source")})
        except ValueError as error:
            audits.append({**entry,"status":"abstained","reason":str(error)})
            continue
        for method,(pred,details) in forecasts.items():
            for h in (1,2):
                actual=panel.loc[(cid,ORIGIN+h)]
                estimated=pred.iloc[h-1]
                # Equal weighting across companies and key lines; divide by realized
                # revenue only for scoring (never a feature), avoiding near-zero profit MAPE.
                loss=float(np.mean(np.abs(actual[KEY_LINES].to_numpy()-estimated[KEY_LINES].to_numpy()))/max(abs(actual.revenue),1e-6))
                results.append({"company_id":cid,"partition":partition,"cohort":cohort,"history_count":n,
                                "year":ORIGIN+h,"horizon":h,"model":method,"loss":loss,
                                **{f"predicted_{k}":estimated[k] for k in LINES},
                                **{f"actual_{k}":actual[k] for k in LINES}})
    return pd.DataFrame(results),pd.DataFrame(audits),payloads


def summarize_predictions(df):
    rows=[]
    for (cohort,method),g in df.groupby(["cohort","model"]):
        row={"cohort":cohort,"model":method,"companies":g.company_id.nunique(),"normalized_mae":g.loss.mean()}
        for line in KEY_LINES:
            a=g[f"actual_{line}"].to_numpy();p=g[f"predicted_{line}"].to_numpy()
            row[f"{line}_wape_pct"]=100*np.abs(a-p).sum()/max(np.abs(a).sum(),1e-6)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cohort","normalized_mae"]).reset_index(drop=True)


def run_private(panel,metadata,split):
    """Train donor models, select by cohort, calibrate separately, then evaluate test firms."""
    groups=[set(ids) for ids in split.values()]
    assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:])
    peer=PeerIndex(panel,metadata,split["train"])
    pooled=PooledRidge().fit(panel,metadata,split["train"])
    val,val_audit,_=batch_predict(split["validation"],panel,metadata,peer,pooled,"validation")
    cal,cal_audit,_=batch_predict(split["calibration"],panel,metadata,peer,pooled,"calibration")
    test,test_audit,payloads=batch_predict(split["test"],panel,metadata,peer,pooled,"test")
    val_summary=summarize_predictions(val)
    selected=val_summary.groupby("cohort",sort=False).first()["model"].to_dict()
    # Selection is based only on validation firms. Calibration companies are separate.
    def select_rows(frame):
        return frame.loc[frame.model.eq(frame.cohort.map(selected))].copy()
    calibration=select_rows(cal)
    calibration["revenue_scaled_abs_error"]=(calibration.actual_revenue-calibration.predicted_revenue).abs()/calibration.predicted_revenue.clip(lower=1e-6)
    widths=calibration.groupby(["cohort","horizon"]).revenue_scaled_abs_error.quantile(.80)
    chosen=select_rows(test)
    width=np.array([widths.loc[(r.cohort,r.horizon)] for r in chosen.itertuples()])*chosen.predicted_revenue.to_numpy()
    chosen["revenue_lower_empirical_80"]=np.maximum(0,chosen.predicted_revenue-width)
    chosen["revenue_upper_empirical_80"]=chosen.predicted_revenue+width
    chosen["revenue_covered_80"]=chosen.actual_revenue.between(chosen.revenue_lower_empirical_80,chosen.revenue_upper_empirical_80)
    chosen_summary=summarize_predictions(chosen)
    chosen_summary=chosen_summary.merge(chosen.groupby("cohort").revenue_covered_80.mean().rename("empirical_80_coverage"),on="cohort")
    audit=pd.concat([val_audit,cal_audit,test_audit],ignore_index=True)
    return {"validation":val_summary,"selected":selected,"test_all":summarize_predictions(test),
            "test_selected":chosen_summary,"predictions":chosen,"audit":audit,
            "cluster_diagnostics":peer.cluster_diagnostics,"selected_k":peer.k,
            "silhouette":peer.silhouette,"cluster_counts":peer.meta.cluster.value_counts().sort_index(),
            "training_examples":pooled.training_examples,"calibration_widths":widths,"payloads":payloads}
