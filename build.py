"""Shared historical backtest and command-line report writer."""
import hashlib
import json
import os
import sqlite3
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np

SOURCES = {
    "train": ("6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d", 4_500_000),
    "eval": ("1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e", 350_000),
}
KEYS = ["store_id", "product_id"]
DATES = [(date(2024, 3, 28) + timedelta(days=i)).isoformat() for i in range(97)]
TRAIN_ORIGINS = (34, 41, 48, 55)
EVAL_ORIGINS = range(62, 91, 7)
SEED = 27
SAMPLE_SIZE = 10_000
PARAMETERS = dict(max_iter=75, max_leaf_nodes=20, learning_rate=.09,
                  random_state=SEED, early_stopping=False)
MODELS = ("Last week", "4-week average", "In-stock average", "Gradient boosting")
OUTAGES = ("No recorded outage", "1\u20133 hours", "4+ hours")


def read_panel(extra=(), *, download=False):
    import pandas as pd

    def read(part, sha, count):
        path = Path("raw", part + ".parquet")
        if download and not path.exists():
            url = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/"
            urllib.request.urlretrieve(url + path.name, path)
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != sha:
                raise ValueError(f"Source changed or incomplete download: {path}")
        frame = pd.read_parquet(path, columns=[*KEYS, "dt", "sale_amount", "stock_hour6_22_cnt", *extra])
        if len(frame) != count:
            raise ValueError(f"Unexpected row count in {path}")
        return frame

    df = pd.concat([read(part, *spec) for part, spec in SOURCES.items()], ignore_index=True)
    if df.isna().any().any() or sorted(df.dt.unique()) != DATES:
        raise ValueError("Missing values or unexpected calendar")
    if df.duplicated(KEYS + ["dt"]).any() or not df.groupby(KEYS).size().eq(len(DATES)).all():
        raise ValueError("Duplicate or incomplete store-product history")
    if not df.stock_hour6_22_cnt.between(0, 16).all():
        raise ValueError("Invalid stockout hours")
    if not np.isfinite(df.sale_amount).all() or df.sale_amount.min() < 0:
        raise ValueError("Invalid sales")
    df.sort_values(KEYS + ["dt"], inplace=True, ignore_index=True)
    return df


def histories(df):
    return (df.sale_amount.to_numpy().reshape(-1, len(DATES)),
            df.stock_hour6_22_cnt.to_numpy().reshape(-1, len(DATES)))


def availability_keys(hours):
    return np.select([hours == 0, hours < 4], [1, 2], default=3).astype(np.int8)


def inputs(sales, hours, t, idx):
    # Last 4 weeks reshaped by weekday relative to each Wednesday origin.
    a=sales[idx,t-28:t].reshape(-1,4,7)
    b=hours[idx,t-28:t].reshape(-1,4,7)
    avg=a.mean(1)
    available=b==0
    adj=np.divide((a*available).sum(1),available.sum(1),out=avg.copy(),where=available.sum(1)>0)
    def repeat(x):return np.broadcast_to(x[:,None],avg.shape)
    scale=repeat(a.mean((1,2))+.1)
    feats=[a[:,-1]/scale,avg/scale,adj/scale,repeat(a[:,-1].mean(1))/scale,
           repeat(a.std((1,2)))/scale,scale,b.mean(1),b[:,-1],repeat(b.mean((1,2))),
           np.broadcast_to(np.arange(7),avg.shape)]
    return np.column_stack([f.ravel() for f in feats]),scale,[a[:,-1],avg,adj]


def fit_model(sales, hours):
    from sklearn.ensemble import HistGradientBoostingRegressor

    idx = np.random.default_rng(SEED).choice(len(sales), SAMPLE_SIZE, replace=False)
    xx, yy, ww = [], [], []
    for t in TRAIN_ORIGINS:
        x, s, _ = inputs(sales, hours, t, idx)
        xx.append(x)
        yy.append((sales[idx, t:t+7] / s).ravel())
        ww.append(s.ravel())
    model = HistGradientBoostingRegressor(**PARAMETERS)
    return model.fit(np.vstack(xx), np.concatenate(yy), sample_weight=np.concatenate(ww))


def predict_week(model, sales, hours, t):
    x, scale, pred = inputs(sales, hours, t, slice(None))
    pred.append(np.maximum(0, model.predict(x).reshape(-1, 7) * scale))
    return pred


def forecasts(sales, hours):
    model = fit_model(sales, hours)
    for t in EVAL_ORIGINS:
        yield t, predict_week(model, sales, hours, t)


def main():
    os.environ["OMP_NUM_THREADS"] = "2"
    import pandas as pd

    for folder in ("raw", "output"):
        Path(folder).mkdir(exist_ok=True)
    df = read_panel(download=True)
    sales, hours = histories(df)
    pairs = df[KEYS].iloc[::len(DATES)].to_numpy()
    del df
    dates = DATES
    records = []
    for t, pred in forecasts(sales, hours):
        for j in range(7):
            y=sales[:,t+j]
            h=hours[:,t+j]
            groups = availability_keys(h)
            for key, group in enumerate(OUTAGES, 1):
                mask = groups == key
                for n,f in zip(MODELS,pred,strict=True):
                    delta=f[mask,j]-y[mask]
                    records.append([dates[t],dates[t+j],group,n,int(mask.sum()),y[mask].sum(),f[mask,j].sum(),abs(delta).sum(),delta.sum()])
    fact=pd.DataFrame(records,columns='week day outage model rows_scored actual forecast abs_error error'.split())
    assert fact.groupby(['week','model']).rows_scored.sum().eq(350000).all()
    assert np.allclose(fact.forecast-fact.actual,fact.error)
    fact.to_csv('output/forecast.csv',index=False,float_format='%.8f')
    db=sqlite3.connect('output/forecast.sqlite')
    fact.to_sql('forecast',db,index=False,if_exists='replace')
    summary=pd.read_sql(Path('score.sql').read_text(),db)
    db.close()
    summary.to_csv('output/scores.csv',index=False)
    print(summary.to_string(index=False))
    # Illustrative matched weekdays chosen after evaluation. Never used for model selection.
    cases=[]
    for cond in [(hours[:,-1]>=8)&(sales[:,-1]<sales[:,-8]*.55)&(hours[:,-8]==0)&(sales[:,-1]>0),
                 (hours[:,-1]==0)&(sales[:,-1]<sales[:,-8]*.55)&(hours[:,-8]==0)&(sales[:,-1]>0)]:
        k=np.flatnonzero(cond & (sales[:,-8]>10))[0]
        cases.append(dict(pair=pairs[k].tolist(),history=sales[k,-29::7].tolist(),
                          hours=hours[k,-29::7].tolist(),forecast=[float(f[k,-1]) for f in pred]))
    data=dict(rows=fact.round(8).values.tolist(),cases=cases,names=MODELS)
    print(cases)
    Path('output/Gleaminary-Forecast.html').write_text(Path('template.html').read_text(encoding='utf8').replace('__PAYLOAD__',json.dumps(data)),encoding='utf8')


if __name__ == "__main__":
    main()
