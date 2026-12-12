"""Calibrate-then-monitor anomaly detection for SKAB test-rig experiments.

Each experiment is treated as one machine start-up. The first FIT_N seconds fit the models, the next THR_N
seconds set the alarm threshold, and everything after that is monitored. No labels are used until evaluation.
"""
import glob, os
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

ALL_SENSORS = ['Accelerometer1RMS', 'Accelerometer2RMS', 'Current', 'Pressure',
               'Temperature', 'Thermocouple', 'Voltage', 'Volume Flow RateRMS']
# Temperature and Thermocouple drift with the thermal state of the rig and are left out of the models.
SENSORS = [s for s in ALL_SENSORS if s not in ('Temperature', 'Thermocouple')]
SINGLE = ['Isolation Forest (tuned)', 'PCA reconstruction error', 'Mahalanobis distance', 'Max |z| baseline']
ENSEMBLE = 'Ensemble (4 detectors)'
BASELINE = 'Isolation Forest (untuned)'   # kept only as the "before tuning" reference
MODELS = SINGLE + [ENSEMBLE]
WINDOW, FIT_N, THR_N, PERSIST = 10, 200, 100, 5
# Window length (s), threshold percentile and persistence (s) for each model. Chosen on the 16 valve1 experiments only
# (tune_all.py, pick.py, ens.py); the other 17 experiments were not used to choose them.
SETTINGS = {'Isolation Forest (tuned)': (10, 90, 8), 'PCA reconstruction error': (20, 99, 8),
            'Mahalanobis distance': (20, 99, 8), 'Max |z| baseline': (10, 95, 8), ENSEMBLE: (10, 99, 12),
            BASELINE: (10, 99, 5)}

FAULTS = {  # from the SKAB data description
    'other/1': 'Fluid leak and addition', 'other/2': 'Fluid leak and addition', 'other/3': 'Fluid leak and addition',
    'other/4': 'Fluid leak and addition', 'other/5': 'Rotor imbalance (sharp)', 'other/6': 'Rotor imbalance (linear)',
    'other/7': 'Rotor imbalance (step)', 'other/8': 'Rotor imbalance (spike)', 'other/9': 'Rotor imbalance (exponential)',
    'other/10': 'Slow water increase', 'other/11': 'Sudden water increase', 'other/12': 'Drain until cavitation',
    'other/13': 'Two-phase flow (cavitation)', 'other/14': 'Warmer water supply'}


def list_experiments(root='data'):
    rows = []
    for g in ('valve1', 'valve2', 'other'):
        for p in glob.glob(os.path.join(root, g, '*.csv')):
            n = os.path.splitext(os.path.basename(p))[0]
            rows.append({'name': f'{g}/{n}', 'group': g, 'path': p, 'num': int(n)})
    df = pd.DataFrame(rows).sort_values(['group', 'num']).reset_index(drop=True)
    df['fault'] = df['name'].map(FAULTS).fillna(df['group'].map({'valve1': 'Inlet valve closed', 'valve2': 'Outlet valve closed'}))
    return df


def load_experiment(path):
    return pd.read_csv(path, sep=';', index_col='datetime', parse_dates=True)


def make_features(d, w=WINDOW, sensors=SENSORS):
    r = d[sensors].rolling(w)
    X = pd.concat([r.mean().add_suffix(' mean'), r.std().add_suffix(' std')], axis=1)
    return X.iloc[w - 1:]


def runs(mask):
    """Start and end index (inclusive) of each run of True in a boolean array."""
    m = np.asarray(mask, dtype=int)
    d = np.diff(np.r_[0, m, 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def persistent(flags, k=PERSIST):
    """An alarm needs k consecutive seconds above the threshold."""
    s = pd.Series(np.asarray(flags, dtype=int))
    return (s.rolling(k).min().fillna(0).values == 1)


def build_detector(Xfit, name, seed=42):
    """Fit one detector on a DataFrame of features. Returns f(X) -> anomaly scores (higher = more unusual).

    'Isolation Forest (tuned)' uses the setup chosen on the valve1 experiments (see tune_if.py): rolling means only,
    PCA-whitened so the trees split on uncorrelated directions, and sub-samples of 64 seconds per tree.
    """
    mean_cols = [c for c in Xfit.columns if c.endswith(' mean')]
    tuned = name == 'Isolation Forest (tuned)'
    cols = mean_cols if tuned else list(Xfit.columns)
    scaler = StandardScaler().fit(Xfit[cols])
    F = scaler.transform(Xfit[cols])
    whit = PCA(whiten=True, svd_solver='full').fit(F) if tuned else None
    prep = (lambda X: whit.transform(scaler.transform(X[cols]))) if tuned else (lambda X: scaler.transform(X[cols]))
    F = prep(Xfit)
    z_idx = [i for i, c in enumerate(cols) if c.endswith(' mean')]
    if tuned:
        m = IsolationForest(n_estimators=300, max_samples=64, random_state=seed).fit(F)
        g = lambda A: -m.score_samples(A)
    elif name == 'Isolation Forest (untuned)':
        m = IsolationForest(n_estimators=200, random_state=seed).fit(F)
        g = lambda A: -m.score_samples(A)
    elif name == 'PCA reconstruction error':
        m = PCA(n_components=0.95, svd_solver='full').fit(F)
        g = lambda A: ((A - m.inverse_transform(m.transform(A))) ** 2).sum(axis=1)
    elif name == 'Mahalanobis distance':
        m = LedoitWolf().fit(F)
        g = lambda A: m.mahalanobis(A)
    else:
        g = lambda A: np.abs(A[:, z_idx]).max(axis=1)
    return lambda X: g(prep(X))


def monitor(d, fit_n=FIT_N, thr_n=THR_N, w=None, k=None, seed=42, sensors=SENSORS, pct=None):
    """Fit each model on the first fit_n seconds, set its threshold on the next thr_n seconds, then monitor.
    Each model uses its own window, threshold percentile and persistence from SETTINGS (w, k and pct override them for all models).
    All outputs are aligned to one timeline that starts once the longest window is available."""
    names = MODELS + [BASELINE]
    st = {m: (w or SETTINGS[m][0], pct or SETTINGS[m][1], k or SETTINGS[m][2]) for m in names}
    t0 = max(max(v[0] for v in st.values()), WINDOW) - 1
    c = fit_n + thr_n
    cache = {}
    def raw(wi, m):
        if (wi, m) not in cache:
            if wi not in cache: cache[wi] = make_features(d, wi, sensors)
            Xw = cache[wi]
            cache[(wi, m)] = build_detector(Xw.iloc[:fit_n], m, seed)(Xw)
        return cache[(wi, m)]
    def chain(s, pct, kk, wi):
        thr = float(np.percentile(s[fit_n:c], pct))
        off = t0 - (wi - 1)
        return s[off:], thr, persistent(s > thr, kk)[off:]
    scores, thr, alarms = {}, {}, {}
    for m in SINGLE + [BASELINE]:
        wi, pct, kk = st[m]
        scores[m], thr[m], alarms[m] = chain(raw(wi, m), pct, kk, wi)
    wi, pct, kk = st[ENSEMBLE]
    ens = np.mean([raw(wi, m) / np.percentile(raw(wi, m)[fit_n:c], 99) for m in SINGLE], axis=0)
    scores[ENSEMBLE], thr[ENSEMBLE], alarms[ENSEMBLE] = chain(ens, pct, kk, wi)
    X = make_features(d, WINDOW, sensors).iloc[t0 - (WINDOW - 1):]
    y = d['anomaly'].values[t0:].astype(int) if 'anomaly' in d else np.zeros(len(X), int)
    return {'X': X, 'y': y, 'scores': pd.DataFrame(scores, index=X.index), 'thr': thr,
            'alarms': pd.DataFrame(alarms, index=X.index), 'start': c, 'fit_n': fit_n}


def monitor_adaptive(d, fit_n=FIT_N, thr_n=THR_N, w=WINDOW, k=PERSIST, seed=42, sensors=SENSORS,
                     refit_every=60, history=300, min_rows=150):
    """Rolling re-calibration. Every refit_every seconds each detector is refitted on recent seconds that were not in alarm
    (older two thirds fit the model, newest third sets the threshold). Scores are reported as score / threshold."""
    X = make_features(d, w, sensors)
    y = d['anomaly'].values[w - 1:].astype(int) if 'anomaly' in d else np.zeros(len(X), int)
    n, c = len(X), fit_n + thr_n
    ratio, alarms = {}, {}
    for name in SINGLE:
        f = build_detector(X.iloc[:fit_n], name, seed)
        thr = np.percentile(f(X.iloc[fit_n:c]), 99)
        r = np.full(n, np.nan); exceed = np.zeros(n, bool); al = np.zeros(n, bool)
        r[:c] = f(X.iloc[:c]) / thr
        t = c
        while t < n:
            e = min(t + refit_every, n)
            r[t:e] = f(X.iloc[t:e]) / thr
            exceed[t:e] = r[t:e] > 1
            al[:e] = persistent(exceed[:e], k)
            lo = max(0, e - history)
            ok = np.where(~al[lo:e])[0] + lo
            if len(ok) >= min_rows:
                cut = int(len(ok) * 2 / 3)
                f = build_detector(X.iloc[ok[:cut]], name, seed)
                thr = np.percentile(f(X.iloc[ok[cut:]]), 99)
            t = e
        ratio[name], alarms[name] = r, al
    return {'X': X, 'y': y, 'scores': pd.DataFrame(ratio, index=X.index), 'thr': {m: 1.0 for m in SINGLE},
            'alarms': pd.DataFrame(alarms, index=X.index), 'start': c, 'fit_n': fit_n}


def event_table(res, model):
    """Per labelled anomaly event: detected? and detection delay in seconds."""
    y, a, c = res['y'], res['alarms'][model].values, res['start']
    out = []
    for s, e in runs(y):
        if s < c:
            continue
        hit = np.where(a[s:e + 1])[0]
        out.append({'start': s, 'end': e, 'length': e - s + 1, 'detected': len(hit) > 0,
                    'delay': float(hit[0]) if len(hit) else np.nan})
    return out
