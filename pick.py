import pandas as pd, numpy as np, tune_all as T
g = pd.read_csv('figures/shared_tuning_grid.csv')
ex = T.ex; tr = ex[ex.group=='valve1']; te = ex[ex.group!='valve1']
best = {}
for m in T.MODELS:
    k = m[:6]
    g['score'] = g[f'{k}_f1']
    r = g.sort_values('score', ascending=False).iloc[0]
    best[m] = (int(r.w), int(r.pct), int(r.k))
    print(m, best[m], 'valve1 F1', round(r.score,3))
for name, rows in [('held-out 17', te), ('all 33', ex)]:
    print(name)
    for m in T.MODELS:
        w, pct, k = best[m]
        o = T.evaluate(rows, w, pct, k)[m]
        print(f"  {m:28s} AUC {o['auc']:.3f} PR {o['ap']:.3f} P {o['prec']:.3f} R {o['rec']:.3f} F1 {o['f1']:.3f}")
