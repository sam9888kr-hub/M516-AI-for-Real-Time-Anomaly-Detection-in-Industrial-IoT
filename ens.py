import itertools, numpy as np, pandas as pd, tune_all as T, pipeline as P
from sklearn.metrics import roc_auc_score, average_precision_score
ex=T.ex; tr=ex[ex.group=='valve1']; te=ex[ex.group!='valve1']
def ens_scores(r, w, members):
    y,S=T.scores(r,w); c=300
    out=0
    for m in members:
        s=S[m].values; ref=s[200:c]
        out=out+s/np.percentile(ref,99)
    return y, out/len(members)
def ev(rows,w,pct,k,members):
    tp=fp=fn=0;au=[];ap=[]
    for _,r in rows.iterrows():
        y,s=ens_scores(r,w,members); c=300
        thr=np.percentile(s[200:c],pct); a=P.persistent(s>thr,k)[c:]; yy=y[c:]
        if yy.sum() in (0,len(yy)): continue
        tp+=(a&(yy==1)).sum(); fp+=(a&(yy==0)).sum(); fn+=(~a&(yy==1)).sum()
        au.append(roc_auc_score(yy,s[c:])); ap.append(average_precision_score(yy,s[c:]))
    p=tp/max(tp+fp,1); rc=tp/max(tp+fn,1)
    return dict(auc=np.mean(au),ap=np.mean(ap),prec=p,rec=rc,f1=2*p*rc/(p+rc))
M=T.MODELS
mem_sets={'PCA+Mahal':[M[1],M[2]],'PCA+Mahal+IF':[M[0],M[1],M[2]],'all4':M}
res=[]
for name,mem in mem_sets.items():
    for w,pct,k in itertools.product([10,20],[95,99],[5,8,12]):
        o=ev(tr,w,pct,k,mem); res.append((name,w,pct,k,o['f1'],o['prec'],o['rec']))
df=pd.DataFrame(res,columns=['set','w','pct','k','f1','prec','rec']).sort_values('f1',ascending=False)
print(df.head(6).to_string())
b=df.iloc[0]; mem=mem_sets[b.set]
for nm,rows in [('held-out',te),('all33',ex)]:
    print(nm,b.set,b.w,b.pct,b.k,{k:round(v,3) for k,v in ev(rows,int(b.w),int(b.pct),int(b.k),mem).items()})
