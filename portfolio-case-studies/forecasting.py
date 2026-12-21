"""Shared time-series utilities. Forecasts are made only from available history."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge


def scores(actual, predicted):
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    if a.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Predictions must be finite and match actual values")
    e = a - p
    mask = np.abs(a) > 1e-8
    denom = np.sum((a-a.mean())**2)
    return {"MAE": float(np.mean(abs(e))), "RMSE": float(np.sqrt(np.mean(e**2))),
            "MAPE_pct": float(np.mean(abs(e[mask]/a[mask]))*100) if mask.any() else None,
            "R2": float(1-np.sum(e**2)/denom) if denom > 0 else None}


def arima_forecast(y, horizon, order=(2, 1, 1)):
    """Conditional least squares ARIMA(p,d,q), d=0 or 1; small orders only.
    This transparent implementation does not provide maximum-likelihood inference.
    """
    y = np.asarray(y, float)
    p,d,q = order
    if d not in (0,1) or len(y) < max(p,q)+12:
        raise ValueError("Insufficient data or unsupported differencing")
    z = np.diff(y) if d else y
    mu, scale = z.mean(), max(z.std(), 1e-8)
    x = (z-mu)/scale
    burn = max(p,q)
    def errors(theta):
        e = np.zeros(len(x))
        for i in range(burn,len(x)):
            estimate = theta[0]
            estimate += sum(theta[1+j]*x[i-j-1] for j in range(p))
            estimate += sum(theta[1+p+j]*e[i-j-1] for j in range(q))
            e[i] = x[i]-estimate
        return e
    fit = least_squares(lambda t: errors(t)[burn:], np.zeros(1+p+q),
                        bounds=([-1]+[-.95]*(p+q),[1]+[.95]*(p+q)),max_nfev=90)
    t=fit.x
    hx, he = list(x), list(errors(t))
    predictions=[]
    for _ in range(horizon):
        value=t[0]+sum(t[1+j]*hx[-j-1] for j in range(p))+sum(t[1+p+j]*he[-j-1] for j in range(q))
        hx.append(value); he.append(0)
        predictions.append(value*scale+mu)
    return y[-1]+np.cumsum(predictions) if d else np.array(predictions)


def seasonal_naive(y,h,period):
    return np.resize(np.asarray(y)[-period:],h)


def calendar_matrix(t, period):
    t=np.asarray(t,float)
    return np.column_stack([t/period]+[f(2*np.pi*k*t/period) for k in (1,2,3)
                                        for f in (np.sin,np.cos)])


def calendar_forecast(y,h,period):
    y=np.asarray(y); n=len(y)
    m=Ridge(alpha=1).fit(calendar_matrix(np.arange(n),period),y)
    return m.predict(calendar_matrix(np.arange(n,n+h),period))


def exp_smooth(y,h,period=None):
    """Additive Holt / Holt-Winters with parameters tuned on training SSE."""
    y=np.asarray(y,float)
    season=np.zeros(period or 1)
    if period:
        if len(y)<2*period: raise ValueError("Need two full seasonal cycles")
        season=y[:period]-y[:period].mean()
        level=y[:period].mean()
        trend=(y[period:2*period].mean()-level)/period
        start=period
        level+=trend*(period-1)
    else:
        level=y[0];trend=y[1]-y[0];start=1
    def simulate(params):
        l,b,s=level,trend,season.copy()
        a,beta,g=params
        e=[]
        for i in range(start,len(y)):
            idx=i%len(s)
            old=l
            pred=l+b+(s[idx] if period else 0)
            e.append(y[i]-pred)
            l=a*(y[i]-s[idx])+(1-a)*(l+b)
            b=beta*(l-old)+(1-beta)*b
            if period: s[idx]=g*(y[i]-l)+(1-g)*s[idx]
        return np.array(e),l,b,s
    fit=least_squares(lambda p: simulate(p)[0], [.3,.08,.2],
                      bounds=([.01,.001,.001],[.99,.99,.99]),max_nfev=100)
    _,l,b,s=simulate(fit.x)
    return np.array([l+(i+1)*b+(s[(len(y)+i)%len(s)] if period else 0)
                     for i in range(h)])


def backtest(y, candidates, origins, horizon):
    """Expanding-window fixed-origin predictions; no actuals within each horizon."""
    rows=[]
    y=np.asarray(y,float)
    for origin in origins:
        for name, model in candidates.items():
            pred=np.asarray(model(y[:origin],horizon))
            for step,(actual,estimate) in enumerate(zip(y[origin:origin+horizon],pred),1):
                rows.append((name,origin,step,float(actual),float(estimate)))
    return pd.DataFrame(rows,columns=["model","origin","step","actual","forecast"])


def rank(backtests):
    rows=[{"model":name,**scores(g.actual,g.forecast)} for name,g in backtests.groupby("model")]
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


def interval_from_errors(pred, errors, level=.95):
    """Empirical symmetric prediction band; coverage is not guaranteed."""
    q=float(np.quantile(np.abs(errors),level))
    return np.asarray(pred)-q,np.asarray(pred)+q


def seasonal_components(y, period):
    y=pd.Series(y, dtype=float)
    trend=y.rolling(period,center=True,min_periods=period).mean()
    residual=y-trend
    seasonal=residual.groupby(np.arange(len(y))%period).transform("mean")
    return pd.DataFrame({"observed":y,"trend":trend,"seasonal":seasonal,
                         "remainder":y-trend-seasonal})
