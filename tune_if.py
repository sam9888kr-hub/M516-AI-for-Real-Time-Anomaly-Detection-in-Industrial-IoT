import itertools, warnings, numpy as np, pandas as pd, time
warnings.filterwarnings('ignore')
import pipeline as P
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
ex=P.list_experiments('data'); ex=ex[ex.name!='other/2']
D={r['name']:P.load_experiment(r['path']) for _,r in ex.iterrows()}
def feats(d,w,kind):
    r=d[P.SENSORS].rolling(w); m=r.mean().add_suffix(' mean'); s=r.std().add_suffix(' std')
    X={'mean':m,'both':pd.concat([m,s],axis=1),'mean+diff':pd.concat([m,m.diff(5).add_suffix(' d5')],axis=1)}[kind]
    return X.iloc[w-1:].dropna() if kind!='mean+diff' else X.iloc[w+4:]
def auc_exp(n,w,kind,ms,mf,whiten,ne=300,fit_n=200):
    d=D[n]; X=feats(d,w,kind); off=len(d)-len(X); y=d['anomaly'].values[off:]
    sc=StandardScaler().fit(X.iloc[:fit_n]); Z=sc.transform(X)
    if whiten:
        p=PCA(whiten=True,svd_solver='full').fit(Z[:fit_n]); Z=p.transform(Z)
    iso=IsolationForest(n_estimators=ne,max_samples=ms,max_features=mf,random_state=42).fit(Z[:fit_n])
    s=-iso.score_samples(Z); c=300
    return roc_auc_score(y[c:],s[c:])
tune=[n for n in D if n.startswith('valve1')]; held=[n for n in D if not n.startswith('valve1')]
grid=list(itertools.product([10,30],['mean','both','mean+diff'],[64,'auto'],[0.5,1.0],[False,True]))
rows=[]
t=time.time()
for w,kind,ms,mf,wh in grid:
    a=[auc_exp(n,w,kind,ms,mf,wh) for n in tune]; rows.append((w,kind,ms,mf,wh,np.mean(a)))
T=pd.DataFrame(rows,columns=['w','feats','max_samples','max_features','whiten','tune_auc']).sort_values('tune_auc',ascending=False)
print(T.head(8).to_string(index=False)); print('worst',T.tune_auc.min(),'time',time.time()-t)
b=T.iloc[0]
print('held-out AUC best',np.mean([auc_exp(n,b.w,b.feats,b.max_samples,b.max_features,b.whiten) for n in held]))
print('held-out AUC default (10,both,auto,1.0,False)',np.mean([auc_exp(n,10,'both','auto',1.0,False) for n in held]))
T.to_csv('figures/if_tuning_grid.csv',index=False)
