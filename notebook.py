# %% [markdown]
# # Early Fault Detection in an Industrial Pump Rig: Calibrate-then-Monitor Anomaly Detection on Real SKAB Data
# **Module:** M516 – Business Project in Big Data & AI  
# **Data:** Skoltech Anomaly Benchmark (SKAB), real sensor recordings from a water-circulation test rig  
# (https://github.com/waico/SKAB, GPL-3.0)
#
# Each experiment is treated as one machine start-up. The first five minutes are assumed healthy and are used to
# fit the detectors and set an alarm threshold. Everything afterwards is monitored. Labels are only used for scoring.

# %% [markdown]
# ## 1 · Imports and settings

# %%
import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import pipeline as P
warnings.filterwarnings('ignore')
np.random.seed(42)
plt.rcParams.update({'figure.facecolor': 'white', 'axes.grid': True, 'grid.alpha': 0.3, 'axes.titlesize': 11, 'axes.labelsize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False})
COL = {'Isolation Forest (tuned)': '#1B5E4B', 'Isolation Forest (untuned)': '#8FC4B4', 'Ensemble (4 detectors)': '#7A4FA0', 'PCA reconstruction error': '#C8553D', 'Mahalanobis distance': '#3B5BA5', 'Max |z| baseline': '#8A8A8A'}
GRP = {'valve1': '#3B5BA5', 'valve2': '#C8553D', 'other': '#2E7D6B'}
import os; os.makedirs('figures', exist_ok=True)

# %% [markdown]
# ## 2 · Data inventory
# 34 fault experiments (valve1: inlet valve closed, valve2: outlet valve closed, other: leaks, imbalance, cavitation, ...)
# plus one long fault-free recording. All files are 1 Hz.

# %%
ex = P.list_experiments('data')
D = {r['name']: P.load_experiment(r['path']) for _, r in ex.iterrows()}
AF = P.load_experiment('data/anomaly-free/anomaly-free.csv')
inv = pd.DataFrame({'group': ex['group'], 'name': ex['name'], 'seconds': [len(D[n]) for n in ex['name']],
                    'anomalous_s': [int(D[n]['anomaly'].sum()) for n in ex['name']],
                    'first_anomaly_s': [int(np.argmax(D[n]['anomaly'].values)) for n in ex['name']]})
g = inv.groupby('group').agg(experiments=('name', 'count'), seconds=('seconds', 'sum'), anomalous_s=('anomalous_s', 'sum'))
g['anomaly_share'] = g['anomalous_s'] / g['seconds']
g.loc['fault-free'] = [1, len(AF), 0, 0.0]
tot_s, tot_a = inv['seconds'].sum() + len(AF), inv['anomalous_s'].sum()
print(g.round(3).to_string())
print(f'Total: {tot_s:,} seconds, {tot_a:,} anomalous ({tot_a/tot_s:.1%}); fault experiments only: {inv.seconds.sum():,} s, {tot_a/inv.seconds.sum():.1%} anomalous')
print('Earliest first anomaly (s):'); print(inv.sort_values('first_anomaly_s').head(3).to_string(index=False))

# %% [markdown]
# ## 3 · Exploratory data analysis

# %%
name = 'valve1/3'; d = D[name]
fig, axes = plt.subplots(4, 2, figsize=(13, 9), sharex=True)
for ax, s in zip(axes.ravel(), P.ALL_SENSORS):
    ax.plot(np.arange(len(d)), d[s].values, lw=0.5, color='#3B5BA5')
    ax.fill_between(np.arange(len(d)), d[s].min(), d[s].max(), where=d['anomaly'].values == 1, color='#C8553D', alpha=0.2)
    ax.set_title(s)
for ax in axes[-1]: ax.set_xlabel('Seconds since start')
fig.suptitle(f'Experiment {name}: eight sensors (shaded = labelled anomaly)', fontweight='bold')
plt.tight_layout(); plt.savefig('figures/fig1_example_experiment.png', dpi=130, bbox_inches='tight'); plt.show()

# %%
# Operating regimes differ between experiments, which is why each experiment is calibrated on its own start-up.
norm = pd.concat([D[n].iloc[:300].assign(group=r['group'], name=n) for n, r in ex.set_index('name').iterrows()])
afn = AF.iloc[:300].assign(group='fault-free', name='anomaly-free')
norm = pd.concat([norm, afn])
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, s in zip(axes, ['Volume Flow RateRMS', 'Current', 'Temperature']):
    order = ['valve1', 'valve2', 'other', 'fault-free']
    sns.boxplot(data=norm, x='group', y=s, order=order, ax=ax, palette=['#3B5BA5', '#C8553D', '#2E7D6B', '#999999'], fliersize=1, linewidth=0.8)
    ax.set_title(f'{s}, first 300 s of each experiment'); ax.set_xlabel('')
plt.tight_layout(); plt.savefig('figures/fig2_regimes.png', dpi=130, bbox_inches='tight'); plt.show()
print(norm.groupby('group')[['Volume Flow RateRMS', 'Current', 'Temperature']].mean().round(2))

# %%
# Pooled correlation of the sensors after standardising each experiment on its own first 300 s
Zs = []
for n, d in D.items():
    base = d[P.ALL_SENSORS].iloc[:300]
    Zs.append(((d[P.ALL_SENSORS] - base.mean()) / base.std().replace(0, 1)).iloc[300:])
Zp = pd.concat(Zs)
anom_all = np.concatenate([D[n]['anomaly'].values[300:] for n in D])
corr = Zp.corr()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, cc, t in zip(axes, [corr, Zp[anom_all == 1].corr()], ['All monitored seconds', 'Anomalous seconds only']):
    sns.heatmap(cc, annot=True, fmt='.2f', cmap='vlag', center=0, vmin=-1, vmax=1, ax=ax, cbar=False, linewidths=0.4, annot_kws={'size': 7})
    ax.set_title(t)
plt.tight_layout(); plt.savefig('figures/fig3_correlation.png', dpi=130, bbox_inches='tight'); plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
inv2 = inv.copy(); inv2['normal_s'] = inv2['seconds'] - inv2['anomalous_s']
agg = inv2.groupby('group')[['normal_s', 'anomalous_s']].sum().loc[['valve1', 'valve2', 'other']]
agg.plot(kind='bar', stacked=True, ax=axes[0], color=['#B8C4DC', '#C8553D'], rot=0); axes[0].set_title('Seconds per experiment group'); axes[0].set_xlabel('')
axes[1].hist(inv['first_anomaly_s'], bins=20, color='#3B5BA5'); axes[1].set_title('Second at which the first anomaly starts'); axes[1].set_xlabel('Seconds since start')
plt.tight_layout(); plt.savefig('figures/fig4_composition.png', dpi=130, bbox_inches='tight'); plt.show()

# %% [markdown]
# ## 4 · Pipeline: calibrate, then monitor
# Features are rolling means and standard deviations of six sensors (Temperature and Thermocouple are left out because
# they drift with the thermal state of the rig). The first 200 s fit the scaler and the models. The next 100 s set the alarm
# threshold at a percentile of the scores. An alarm needs several consecutive seconds above the threshold. Each model has its own
# window length, threshold percentile and persistence (`P.SETTINGS`), chosen on the 16 valve1 experiments only. The ensemble
# averages the four detectors after dividing each score by its own 99th percentile on the threshold-setting seconds.

# %%
import inspect
print(inspect.getsource(P.monitor))

# %% [markdown]
# ## 5 · Run all experiments

# %%
def evaluate_run(res, model):
    c = res['start']; y = res['y'][c:]; s = res['scores'][model].values[c:]; a = res['alarms'][model].values[c:]
    ev = P.event_table(res, model)
    onsets = [st for st, _ in P.runs(a)]
    return {'auc': roc_auc_score(y, s), 'ap': average_precision_score(y, s),
            'tp': int((a & (y == 1)).sum()), 'fp': int((a & (y == 0)).sum()), 'fn': int((~a & (y == 1)).sum()), 'tn': int((~a & (y == 0)).sum()),
            'events': len(ev), 'detected': int(sum(e['detected'] for e in ev)), 'delays': [e['delay'] for e in ev if e['detected']],
            'false_onsets': int(sum(1 for st in onsets if y[st] == 0)), 'normal_s': int((y == 0).sum())}

RES = {}; rows = []; skipped = []
for _, r in ex.iterrows():
    d = D[r['name']]
    res = P.monitor(d)
    if np.argmax(res['y']) < res['start']:
        skipped.append(r['name']); continue
    RES[r['name']] = res
    for m in P.MODELS + [P.BASELINE]:
        rows.append({'name': r['name'], 'group': r['group'], 'fault': r['fault'], 'model': m, **evaluate_run(res, m)})
R = pd.DataFrame(rows)
print('Skipped (anomaly starts before monitoring begins):', skipped)
print('Experiments evaluated:', len(RES), '| monitored seconds:', int(R[R.model == P.MODELS[0]]['tp'].sum() + R[R.model == P.MODELS[0]]['fn'].sum() + R[R.model == P.MODELS[0]]['fp'].sum() + R[R.model == P.MODELS[0]]['tn'].sum()))

# %% [markdown]
# ## 6 · Evaluation

# %%
def summarise(R, models=None):
    out = []
    for m in (models or sorted(R.model.unique(), key=lambda x: (P.MODELS + [P.BASELINE]).index(x))):
        q = R[R.model == m]
        tp, fp, fn = q.tp.sum(), q.fp.sum(), q.fn.sum()
        prec, rec = tp / (tp + fp), tp / (tp + fn)
        delays = np.concatenate([np.array(x) for x in q.delays]) if len(q) else np.array([])
        out.append({'model': m, 'ROC-AUC': q.auc.mean(), 'PR-AUC': q.ap.mean(), 'precision': prec, 'recall': rec, 'F1': 2 * prec * rec / (prec + rec),
                    'event detection rate': q.detected.sum() / q.events.sum(), 'median delay (s)': np.median(delays),
                    'false alarms per hour': q.false_onsets.sum() / (q.normal_s.sum() / 3600)})
    return pd.DataFrame(out).set_index('model')
S = summarise(R, P.MODELS)
S_all = summarise(R); print(S_all.round(3))
print('Random PR-AUC level (share of anomalous seconds):', round(1 - R[R.model == P.MODELS[0]].eval('tn+fp').sum() / R[R.model == P.MODELS[0]].eval('tn+fp+tp+fn').sum(), 3))
S.round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, cols, t in zip(axes, [['ROC-AUC', 'PR-AUC'], ['precision', 'recall', 'F1'], ['event detection rate']], ['Ranking quality (mean per experiment)', 'Alarm quality (pooled seconds)', 'Event detection rate']):
    S[cols].plot(kind='bar', ax=ax, rot=20, width=0.8); ax.set_title(t); ax.set_xlabel(''); ax.set_ylim(0, 1.05)
    for c in ax.containers: ax.bar_label(c, fmt='%.2f', fontsize=7)
    ax.set_xticklabels([x.get_text().replace(' ', '\n', 1) for x in ax.get_xticklabels()], fontsize=8); ax.legend(fontsize=7, loc='lower right')
plt.tight_layout(); plt.savefig('figures/fig5_metrics.png', dpi=130, bbox_inches='tight'); plt.show()

# %%
# Pooled ROC and per-experiment AUC heatmap
fig, axes = plt.subplots(1, 2, figsize=(14, 8.5), gridspec_kw={'width_ratios': [1, 1.4]})
for m in P.MODELS:
    ys = np.concatenate([RES[n]['y'][RES[n]['start']:] for n in RES])
    # pooled ROC on per-experiment rank-normalised scores
    sc = np.concatenate([pd.Series(RES[n]['scores'][m].values[RES[n]['start']:]).rank(pct=True).values for n in RES])
    f, t, _ = roc_curve(ys, sc); axes[0].plot(f, t, color=COL[m], lw=2, label=f'{m} ({roc_auc_score(ys, sc):.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.4); axes[0].set_xlabel('False positive rate'); axes[0].set_ylabel('True positive rate'); axes[0].legend(fontsize=8, loc='lower right')
axes[0].set_title('Pooled ROC (scores rank-normalised per experiment)')
H = R.pivot(index='name', columns='model', values='auc')[P.MODELS]
H = H.loc[ex['name'][ex['name'].isin(H.index)]]
sns.heatmap(H, annot=True, fmt='.2f', cmap='RdYlGn', vmin=0.4, vmax=1, ax=axes[1], cbar=False, annot_kws={'size': 7}, yticklabels=True); axes[1].set_yticklabels(axes[1].get_yticklabels(), fontsize=7); axes[1].set_title('ROC-AUC per experiment'); axes[1].set_ylabel('')
axes[1].set_xticklabels([x.get_text().replace(' ', '\n', 1) for x in axes[1].get_xticklabels()], fontsize=7)
plt.tight_layout(); plt.savefig('figures/fig6_roc_heatmap.png', dpi=130, bbox_inches='tight'); plt.show()

# %% [markdown]
# ## 6b · Tuning the Isolation Forest
# The untuned Isolation Forest is weak (it is kept only as the before-tuning reference). To improve it without peeking at the test labels, a grid search over window length,
# feature view, `max_samples`, `max_features` and PCA whitening was run on the 16 **valve1** experiments only (`tune_if.py`).
# The chosen setup is then scored on the 17 **held-out** experiments (valve2 and other) that the search never saw.

# %%
grid = pd.read_csv('figures/if_tuning_grid.csv')
print(grid.head(8).to_string(index=False))
print('Mean tuning ROC-AUC with whitening   :', round(grid[grid.whiten].tune_auc.mean(), 3))
print('Mean tuning ROC-AUC without whitening:', round(grid[~grid.whiten].tune_auc.mean(), 3))
held = R[(R.group != 'valve1')]; tuned_on = R[R.group == 'valve1']
HO = pd.DataFrame({'tuned on valve1 (16 exp.)': tuned_on.groupby('model').auc.mean(), 'held-out (17 exp.)': held.groupby('model').auc.mean()}).loc[P.MODELS + [P.BASELINE]]
HO.round(3)

# %%
# All final models scored on the 17 held-out experiments only (settings were chosen on valve1)
S_ho = summarise(R[R.group != 'valve1']); print(S_ho.round(3))

# %% [markdown]
# ## 7 · Results by experiment group and fault type

# %%
byg = R.groupby(['group', 'model']).agg(auc=('auc', 'mean'), detected=('detected', 'sum'), events=('events', 'sum')).reset_index()
byg['det_rate'] = byg.detected / byg.events
tab_g = byg.pivot(index='group', columns='model', values='auc')[P.MODELS].loc[['valve1', 'valve2', 'other']]
tab_d = byg.pivot(index='group', columns='model', values='det_rate')[P.MODELS].loc[['valve1', 'valve2', 'other']]
print('Mean ROC-AUC'); print(tab_g.round(3)); print('Event detection rate'); print(tab_d.round(3))
fo = R[(R.group == 'other') & (R.model == 'Mahalanobis distance')][['name', 'fault', 'auc', 'detected', 'events']]
fo2 = R[(R.group == 'other') & (R.model == 'Max |z| baseline')][['name', 'auc']].rename(columns={'auc': 'auc_z'})
fo = fo.merge(fo2, on='name'); print(fo.round(3).to_string(index=False))

# %% [markdown]
# ## 8 · Alarm timelines

# %%
fig, axes = plt.subplots(3, 1, figsize=(13, 9))
for ax, n in zip(axes, ['valve1/3', 'valve2/1', 'other/12']):
    res = RES[n]; c = res['start']; m = 'Mahalanobis distance'; s = res['scores'][m].values
    ax.plot(s, color=COL[m], lw=0.8); ax.axhline(res['thr'][m], color='k', ls='--', lw=1, label='threshold')
    ax.fill_between(range(len(s)), 0, s.max(), where=res['y'] == 1, color='#C8553D', alpha=0.18, label='labelled anomaly')
    al = res['alarms'][m].values; ax.fill_between(range(len(s)), 0, s.max(), where=al, color='#3B5BA5', alpha=0.12, label='alarm')
    ax.axvspan(0, 200, color='#2E7D6B', alpha=0.10); ax.axvspan(200, c, color='#E0B44C', alpha=0.15)
    ax.set_yscale('log'); ax.set_title(f"{n}: {ex.set_index('name').loc[n, 'fault']}  (green = fit, yellow = threshold, then monitoring)")
    ax.legend(loc='upper left', fontsize=7, ncol=3)
axes[-1].set_xlabel('Seconds since start (after the first 9 s feature window)')
plt.tight_layout(); plt.savefig('figures/fig7_timelines.png', dpi=130, bbox_inches='tight'); plt.show()

# %% [markdown]
# ## 9 · Detection delay and sensor contributions

# %%
dl = []
for _, q in R.iterrows():
    for v in q.delays: dl.append({'model': q.model, 'delay': v, 'group': q.group})
dl = pd.DataFrame(dl)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
sns.boxplot(data=dl, x='model', y='delay', order=P.MODELS, palette=[COL[m] for m in P.MODELS], ax=axes[0], fliersize=2, linewidth=0.8)
axes[0].set_yscale('symlog'); axes[0].set_ylabel('Seconds from event start to first alarm'); axes[0].set_xlabel('')
axes[0].set_xticklabels([m.replace(' ', '\n', 1) for m in P.MODELS], fontsize=8); axes[0].set_title('Detection delay of detected events')
contrib = {}
for n, res in RES.items():
    X = res['X']; base = X.iloc[:res['fit_n']]; Z = (X - base.mean()) / base.std().replace(0, np.nan)
    Z = Z[[c for c in X.columns if c.endswith(' mean')]].abs().iloc[res['start']:]
    yy = res['y'][res['start']:]
    contrib[n] = (Z[yy == 1].median() - Z[yy == 0].median()).values
C = pd.DataFrame(contrib, index=[s.replace(' mean', '') for s in [c for c in res['X'].columns if c.endswith(' mean')]]).T
C['group'] = [ex.set_index('name').loc[n, 'group'] for n in C.index]
Cg = C.groupby('group').median().loc[['valve1', 'valve2', 'other']]
sns.heatmap(Cg, annot=True, fmt='.1f', cmap='mako_r', ax=axes[1], linewidths=0.4, cbar_kws={'label': 'median |z| anomalous minus normal'})
axes[1].set_title('Which sensors move during faults'); axes[1].set_ylabel('')
plt.tight_layout(); plt.savefig('figures/fig8_delay_sensors.png', dpi=130, bbox_inches='tight'); plt.show()
print(dl.groupby('model').delay.describe().round(1)); print(Cg.round(2))

# %% [markdown]
# ## 10 · False alarms on a long fault-free recording
# The 9,405-second fault-free file is run through the same calibrate-then-monitor procedure.

# %%
rf = P.monitor(AF); c = rf['start']; hrs = (len(rf['alarms']) - c) / 3600
ff = {}
for m in P.MODELS:
    a = rf['alarms'][m].values[c:]
    ff[m] = {'alarmed share, first 20 min': a[:1200].mean(), 'alarmed share, whole run': a.mean(), 'alarm onsets per hour': len(P.runs(a)) / hrs}
FF = pd.DataFrame(ff).T; print(f'Monitored fault-free time: {hrs:.2f} h'); print(FF.round(3))
print('Drift of the fault-free recording (mean per 10 min):')
print(AF[['Volume Flow RateRMS', 'Current', 'Temperature', 'Thermocouple']].resample('30min').mean().round(2))
fig, axes = plt.subplots(len(P.MODELS), 1, figsize=(13, 8), sharex=True)
SHORT = {'Isolation Forest (tuned)': 'IF tuned', 'Isolation Forest (untuned)': 'IF untuned', 'PCA reconstruction error': 'PCA', 'Mahalanobis distance': 'Mahalanobis', 'Max |z| baseline': 'Max |z|', 'Ensemble (4 detectors)': 'Ensemble'}
for ax, m in zip(axes, P.MODELS):
    s = rf['scores'][m].values; ax.plot(s, color=COL[m], lw=0.6); ax.axhline(rf['thr'][m], color='k', ls='--', lw=1)
    ax.fill_between(range(len(s)), 0, s.max(), where=rf['alarms'][m].values, color='#C8553D', alpha=0.25); ax.set_yscale('log'); ax.set_ylabel(SHORT[m], fontsize=8)
axes[0].set_title('Scores on the fault-free recording (red = alarm)'); axes[-1].set_xlabel('Seconds since start')
plt.tight_layout(); plt.savefig('figures/fig9_faultfree.png', dpi=130, bbox_inches='tight'); plt.show()

# %% [markdown]
# ## 11 · Sensitivity to calibration length and alarm persistence

# %%
def sens(fit_n=200, thr_n=100, k=None):
    rows = []
    for n, d in D.items():
        res = P.monitor(d, fit_n=fit_n, thr_n=thr_n, k=k)
        if np.argmax(res['y']) < res['start']: continue
        for m in P.MODELS: rows.append({'name': n, 'model': m, **evaluate_run(res, m)})
    return summarise(pd.DataFrame(rows))
SE = []
for fn in (100, 200, 300):
    s_ = sens(fit_n=fn); s_['fit_s'] = fn; SE.append(s_.reset_index())
SE = pd.concat(SE)
print(SE.pivot(index='fit_s', columns='model', values='ROC-AUC')[P.MODELS].round(3))
print(SE.pivot(index='fit_s', columns='model', values='F1')[P.MODELS].round(3))
SK = []
for k in (3, 8, 15):
    s_ = sens(k=k); s_['k'] = k; SK.append(s_.reset_index())
SK = pd.concat(SK)
print(SK[SK.model == 'Mahalanobis distance'][['k', 'event detection rate', 'median delay (s)', 'false alarms per hour', 'precision', 'recall']].round(3))

# %% [markdown]
# ## 11b · Does rolling re-calibration fix the drift?
# Every 60 s each detector is refitted on recent seconds that were not in alarm.

# %%
rows = []
for n, d in D.items():
    res = P.monitor_adaptive(d)
    if np.argmax(res['y']) < res['start']: continue
    for m in P.SINGLE: rows.append({'name': n, 'model': m, **evaluate_run(res, m)})
RA = pd.DataFrame(rows); SA = summarise(RA)
ra = P.monitor_adaptive(AF); ca = ra['start']
FA = pd.DataFrame({m: {'alarmed share, whole run': ra['alarms'][m].values[ca:].mean(),
                       'alarm onsets per hour': len(P.runs(ra['alarms'][m].values[ca:])) / hrs} for m in P.SINGLE}).T
print('Adaptive, fault experiments'); print(SA.round(3)); print('Adaptive, fault-free recording'); print(FA.round(3))

# %% [markdown]
# ## 12 · Save results for the dashboard and report

# %%
summary = {'n_experiments': len(RES), 'skipped': skipped, 'total_seconds': int(tot_s), 'anomalous_seconds': int(tot_a),
           'metrics': S.reset_index().to_dict(orient='records'), 'metrics_with_baseline': S_all.reset_index().to_dict(orient='records'), 'metrics_heldout': S_ho.reset_index().to_dict(orient='records'), 'by_group_auc': tab_g.reset_index().to_dict(orient='records'),
           'by_group_detection': tab_d.reset_index().to_dict(orient='records'), 'fault_free': FF.reset_index().to_dict(orient='records'),
           'fault_free_hours': hrs, 'adaptive_metrics': SA.reset_index().to_dict(orient='records'), 'adaptive_fault_free': FA.reset_index().to_dict(orient='records'), 'sens_fit': SE.to_dict(orient='records'), 'sens_persist': SK.to_dict(orient='records'),
           'sensor_contrib': Cg.reset_index().to_dict(orient='records'),
           'delay_stats': dl.groupby('model').delay.describe().reset_index().to_dict(orient='records')}
json.dump(summary, open('figures/summary_stats.json', 'w'), indent=2, default=float)
R.drop(columns='delays').to_csv('figures/per_experiment_results.csv', index=False)
print('saved')
