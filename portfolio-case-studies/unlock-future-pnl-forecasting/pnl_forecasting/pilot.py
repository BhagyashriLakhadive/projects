"""Quarterly forecasting model-switching pilot using Statsmodels ETS and VAR."""
from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from .financials import DRIVERS, NONNEGATIVE, LINES, KEY_LINES, prepare_forecast, scale_normalized_error, line_metrics, coherence_error
from .ingestion import normalize_filings, quarterly_history

CANDIDATES = ["seasonal_naive","holt_damped","holt_winters","var_1","var_2"]


class IneligibleModel(ValueError):
    pass


def transformed(y: pd.DataFrame) -> np.ndarray:
    # Nonnegative flows: log1p; signed other income: asinh.
    x = y[DRIVERS].to_numpy(dtype=float).copy()
    idx = DRIVERS.index("other_income_net")
    x[:,idx] = np.arcsinh(x[:,idx])
    for j in range(len(DRIVERS)):
        if j != idx:
            x[:,j] = np.log1p(x[:,j])
    return x


def inverse_transform(x: np.ndarray) -> pd.DataFrame:
    arr = np.asarray(x,dtype=float).copy()
    if not np.isfinite(arr).all() or np.max(np.abs(arr)) > 30:
        raise IneligibleModel("unstable back-transformation")
    idx = DRIVERS.index("other_income_net")
    arr[:,idx] = np.sinh(arr[:,idx])
    for j in range(len(DRIVERS)):
        if j != idx:
            arr[:,j] = np.expm1(arr[:,j])
    return prepare_forecast(pd.DataFrame(arr,columns=DRIVERS))


def forecast_model(name: str, history: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, dict]:
    n = len(history)
    if n < 8:
        raise IneligibleModel("fewer than two complete quarterly cycles")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if name == "seasonal_naive":
        raw = np.tile(history[DRIVERS].to_numpy()[-4:],(int(np.ceil(horizon/4)),1))[:horizon]
        return prepare_forecast(pd.DataFrame(raw,columns=DRIVERS)), {"eligible":True}
    x = transformed(history)
    if name in {"holt_damped","holt_winters"}:
        seasonal = "add" if name == "holt_winters" else None
        if n < (16 if seasonal else 12):
            raise IneligibleModel("insufficient history for smoothing configuration")
        pred = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",category=RuntimeWarning)
            warnings.simplefilter("error",category=ConvergenceWarning)
            for j in range(x.shape[1]):
                # Flat observed series is forecast at the observed level.
                if np.std(x[:,j]) < 1e-8:
                    pred.append(np.repeat(x[-1,j],horizon))
                    continue
                fitted = ExponentialSmoothing(x[:,j],trend="add",damped_trend=True,
                    seasonal=seasonal,seasonal_periods=4 if seasonal else None,
                    initialization_method="estimated").fit(optimized=True)
                pred.append(fitted.forecast(horizon))
        return inverse_transform(np.column_stack(pred)), {"eligible":True,"seasonal":seasonal or "none"}
    if name.startswith("var_"):
        lag = int(name.split("_")[-1])
        delta = np.diff(x,axis=0)
        k = delta.shape[1]
        parameters_per_equation = 1 + k*lag
        # Conservative illustrative gate. Not a universal theorem about sample size.
        if len(delta)-lag < 3*parameters_per_equation:
            raise IneligibleModel(f"insufficient observations for VAR({lag}): {len(delta)-lag} vs {3*parameters_per_equation}")
        mu, sigma = delta.mean(axis=0), delta.std(axis=0)
        if np.min(sigma) < 1e-8:
            raise IneligibleModel("constant differenced driver")
        z = (delta-mu)/sigma
        design = np.column_stack([np.ones(len(z)-lag)]+[z[lag-i:len(z)-i] for i in range(1,lag+1)])
        condition = float(np.linalg.cond(design))
        if not np.isfinite(condition) or condition > 1e5:
            raise IneligibleModel("ill-conditioned lag design")
        result = VAR(z).fit(lag,trend="c")
        if not result.is_stable(verbose=False):
            raise IneligibleModel("unstable fitted VAR")
        # ADF on transformed differences is diagnostic only; short tests have low power.
        adf_p = []
        for j in range(k):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore",message="adfuller currently returns",category=FutureWarning)
                    adf_p.append(float(adfuller(z[:,j],maxlag=min(4,len(z)//5),autolag="AIC")[1]))
            except ValueError:
                adf_p.append(None)
        future_delta = result.forecast(z[-lag:],horizon)*sigma+mu
        future = x[-1]+np.cumsum(future_delta,axis=0)
        return inverse_transform(future), {"eligible":True,"lag":lag,"condition_number":condition,
            "stable":True,"adf_difference_p_values":adf_p}
    raise ValueError(f"unknown model {name}")


def validated_forecast(name, history, h):
    """Convert known numerical-fitting failures into auditable eligibility decisions."""
    try:
        return forecast_model(name,history,h)
    except (IneligibleModel,ValueError,np.linalg.LinAlgError,OverflowError,ConvergenceWarning) as exc:
        raise IneligibleModel(str(exc)) from exc


@dataclass
class Selection:
    name: str
    ranking: pd.DataFrame
    diagnostics: list


def select_model(history: pd.DataFrame, origins: list[int], horizon=8) -> Selection:
    rows,diagnostics = [],[]
    for name in CANDIDATES:
        scores=[]
        for origin in origins:
            try:
                pred, diag=validated_forecast(name,history.iloc[:origin],horizon)
                actual=history.iloc[origin:origin+horizon]
                if len(actual)!=horizon:
                    raise IneligibleModel("incomplete validation window")
                # Equal weight to the requested 4- and 8-quarter horizons.
                loss4=scale_normalized_error(actual.iloc[:4],pred.iloc[:4],history.iloc[:origin])
                loss8=scale_normalized_error(actual,pred,history.iloc[:origin])
                scores.append((loss4+loss8)/2)
                diagnostics.append({"model":name,"origin":str(history.index[origin-1]),"status":"eligible",**diag})
            except IneligibleModel as exc:
                diagnostics.append({"model":name,"origin":str(history.index[origin-1]),"status":"ineligible","reason":str(exc)})
        rows.append({"model":name,"validation_loss":float(np.mean(scores)) if len(scores)==len(origins) else np.nan,
                     "successful_folds":len(scores),"required_folds":len(origins)})
    ranking=pd.DataFrame(rows).sort_values("validation_loss",na_position="last").reset_index(drop=True)
    if ranking.validation_loss.notna().sum()==0:
        raise RuntimeError("No candidate eligible on all validation folds.")
    return Selection(str(ranking.iloc[0].model),ranking,diagnostics)


def safe_predict(chosen: str, history: pd.DataFrame, h: int):
    try:
        pred,diag=validated_forecast(chosen,history,h)
        return pred,chosen,diag
    except IneligibleModel as error:
        pred,diag=validated_forecast("seasonal_naive",history,h)
        return pred,"seasonal_naive",{**diag,"fallback_reason":str(error)}


def run_pilot(companies):
    """Selection folds, separate calibration block, unseen holdout, then full-history forecast."""
    histories, selections, forecasts, test_predictions, metrics, diagnostics, validations, calibration = {},[],[],[],[],[],[],[]
    for company in companies:
        cid=company["company_id"]
        normalized,issues=normalize_filings(company,"2025-03-31")
        history=quarterly_history(normalized)
        if len(history)<64:
            raise ValueError("Synthetic pilot requires at least 64 consecutive quarters.")
        histories[cid]=history
        n=len(history); test_origin=n-8; calibration_origin=n-16
        # Nonoverlapping eight-quarter validation periods end before calibration.
        origins=[n-40,n-32,n-24]
        selection=select_model(history.iloc[:calibration_origin],origins,8)
        diag=selection.diagnostics
        for entry in diag:
            diagnostics.append({"company_id":cid,**entry})
        validations.append(selection.ranking.assign(company_id=cid))
        cp,cal_method,cal_diag=safe_predict(selection.name,history.iloc[:calibration_origin],8)
        ca=history.iloc[calibration_origin:test_origin]
        cal_scale=history.revenue.iloc[:calibration_origin].abs().mean()
        for step in range(8):
            calibration.append({"company_id":cid,"step":step+1,"horizon_group":"year_1" if step<4 else "year_2",
                                "scaled_abs_revenue_error":abs(ca.revenue.iloc[step]-cp.revenue.iloc[step])/cal_scale})
        tp, test_method, test_diag=safe_predict(selection.name,history.iloc[:test_origin],8)
        future, final_method, final_diag=safe_predict(selection.name,history,8)
        actual=history.iloc[test_origin:]
        for horizon in (4,8):
            table=line_metrics(actual.iloc[:horizon],tp.iloc[:horizon],history.iloc[:test_origin])
            metrics.append(table.assign(company_id=cid,horizon_quarters=horizon,model=test_method))
        selections.append({"company_id":cid,"industry":company["industry"],"quarters":n,
                            "chosen_model":selection.name,"calibration_model":cal_method,"holdout_model":test_method,
                            "final_model":final_method,"validation_loss":selection.ranking.iloc[0].validation_loss,
                            "holdout_loss":scale_normalized_error(actual,tp,history.iloc[:test_origin]),
                            "calibration_fallback":cal_diag.get("fallback_reason",""),
                            "holdout_fallback":test_diag.get("fallback_reason",""),
                            "final_fallback":final_diag.get("fallback_reason","")})
        for step in range(8):
            test_predictions.append({"company_id":cid,"period":str(actual.index[step]),"step":step+1,"model":test_method,
                                     "historical_revenue_scale":float(history.revenue.iloc[:test_origin].mean()),
                                     **{f"actual_{k}":actual[k].iloc[step] for k in LINES},
                                     **{f"predicted_{k}":tp[k].iloc[step] for k in LINES}})
            forecasts.append({"company_id":cid,"period":str(history.index[-1]+step+1),"step":step+1,"model":final_method,
                              "historical_revenue_scale":float(history.revenue.mean()),**future.iloc[step].to_dict()})
        assert coherence_error(future)<1e-8
    cal=pd.DataFrame(calibration)
    # Pooled holdout-independent calibration: imperfect dependence and small sample disclosed.
    quantiles=cal.groupby("horizon_group").scaled_abs_revenue_error.quantile(.80).to_dict()
    test_frame=pd.DataFrame(test_predictions); future_frame=pd.DataFrame(forecasts)
    for frame,center in [(test_frame,"predicted_revenue"),(future_frame,"revenue")]:
        width=frame.step.map(lambda s:quantiles["year_1" if s<=4 else "year_2"])*frame.historical_revenue_scale
        frame["revenue_lower_empirical_80"]=(frame[center]-width).clip(lower=0)
        frame["revenue_upper_empirical_80"]=frame[center]+width
    test_frame["revenue_covered_80"]=test_frame.actual_revenue.between(test_frame.revenue_lower_empirical_80,test_frame.revenue_upper_empirical_80)
    return {"histories":histories,"selection":pd.DataFrame(selections),"validation":pd.concat(validations,ignore_index=True),
            "calibration":cal,"test":test_frame,"forecasts":future_frame,
            "metrics":pd.concat(metrics,ignore_index=True),"diagnostics":diagnostics}
