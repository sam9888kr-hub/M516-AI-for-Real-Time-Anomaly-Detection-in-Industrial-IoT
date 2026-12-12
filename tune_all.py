"""Tune shared monitoring settings (window, threshold percentile, persistence) on valve1 only; report held-out scores."""
import itertools, sys, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import pipeline as P
warnings.filterwarnings('ignore')
ex = P.list_experiments()
ex = ex[ex.name != 'other/2'].reset_index(drop=True)
MODELS = [m for m in P.MODELS if m != 'Isolation Forest (untuned)']
cache = {}
def scores(row, w):
    key = (row['name'], w)
    if key not in cache:
        d = P.load_experiment(row['path']); X = P.make_features(d, w)
        y = d['anomaly'].values[w-1:].astype(int)
        cache[key] = (y, pd.DataFrame({m: P.build_detector(X.iloc[:200], m)(X) for m in MODELS}))
    return cache[key]
def evaluate(rows, w, pct, k):
    out = {}
    for m in MODELS:
        tp=fp=fn=tn=0; aucs=[]; aps=[]
        for _, r in rows.iterrows():
            y, S = scores(r, w); s = S[m].values; c = 300
            thr = np.percentile(s[200:c], pct)
            a = P.persistent(s > thr, k)[c:]; yy = y[c:]
            if yy.sum() == 0 or yy.sum() == len(yy): continue
            tp += (a & (yy==1)).sum(); fp += (a & (yy==0)).sum(); fn += (~a & (yy==1)).sum(); tn += (~a & (yy==0)).sum()
            aucs.append(roc_auc_score(yy, s[c:])); aps.append(average_precision_score(yy, s[c:]))
        p = tp/max(tp+fp,1); rc = tp/max(tp+fn,1); f1 = 2*p*rc/max(p+rc,1e-9)
        out[m] = dict(auc=np.mean(aucs), ap=np.mean(aps), prec=p, rec=rc, f1=f1)
    return out
if __name__ == '__main__':
    tr = ex[ex.group=='valve1']; te = ex[ex.group!='valve1']
    rows = []
    for w, pct, k in itertools.product([10, 20, 30], [90, 95, 99], [3, 5, 8]):
        o = evaluate(tr, w, pct, k)
        rows.append(dict(w=w, pct=pct, k=k, **{f'{m[:6]}_{q}': o[m][q] for m in MODELS for q in ('f1','prec','rec')}))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('figures/shared_tuning_grid.csv', index=False)
