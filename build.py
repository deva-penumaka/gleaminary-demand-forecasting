"""Run from this directory with Python 3.12. No network required after initial download."""
import os
os.environ['OMP_NUM_THREADS']='2'
import hashlib, json, urllib.request, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

for folder in ['raw','output']:
    Path(folder).mkdir(exist_ok=True)
keys=['store_id','product_id']
def read(part,sha):
    path=Path('raw',part+'.parquet')
    if not path.exists():
        urllib.request.urlretrieve('https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/'+path.name,path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError('Source changed or incomplete download: '+str(path))
    return pd.read_parquet(path,columns=keys+['dt','sale_amount','stock_hour6_22_cnt'])
df=pd.concat([read('train','6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d'),
              read('eval','1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e')],ignore_index=True)
dates=pd.date_range('2024-03-28',periods=97).strftime('%Y-%m-%d').tolist()
assert sorted(df.dt.unique())==dates and not df.isna().any().any()
assert not df.duplicated(keys+['dt']).any() and df.stock_hour6_22_cnt.between(0,16).all()
assert (df.groupby(keys).size()==97).all() and len(df)==4850000
df.sort_values(keys+['dt'],inplace=True)
sales=df.sale_amount.to_numpy().reshape(-1,97)
hours=df.stock_hour6_22_cnt.to_numpy().reshape(-1,97)
pairs=df[keys].iloc[::97].to_numpy()
assert np.isfinite(sales).all() and sales.min()>=0
del df
def inputs(t,idx):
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
# Fixed model, four disjoint training target weeks, seeded sample of series.
idx=np.random.default_rng(27).choice(len(sales),10000,replace=False)
xx=[]; yy=[]; ww=[]
for t in [34,41,48,55]:
    x,s,_=inputs(t,idx)
    xx.append(x); yy.append((sales[idx,t:t+7]/s).ravel()); ww.append(s.ravel())
model=HistGradientBoostingRegressor(max_iter=75,max_leaf_nodes=20,learning_rate=.09,
        random_state=27,early_stopping=False)
model.fit(np.vstack(xx),np.concatenate(yy),sample_weight=np.concatenate(ww))
names=['Last week','4-week average','In-stock average','Gradient boosting']
records=[]
for t in range(62,91,7):
    x,s,pred=inputs(t,slice(None))
    pred.append(np.maximum(0,model.predict(x).reshape(-1,7)*s))
    for j in range(7):
        y=sales[:,t+j]
        h=hours[:,t+j]
        for group,mask in [('No recorded outage',h==0),('1–3 hours',(h>0)&(h<4)),('4+ hours',h>=4)]:
            for n,f in zip(names,pred):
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
data=dict(rows=fact.round(8).values.tolist(),cases=cases,names=names)
print(cases)
Path('output/Gleaminary-Forecast.html').write_text(Path('template.html').read_text(encoding='utf8').replace('__PAYLOAD__',json.dumps(data)),encoding='utf8')
