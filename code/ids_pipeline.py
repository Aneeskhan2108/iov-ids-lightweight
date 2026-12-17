# %% [markdown]
# # Lightweight detection of Sybil and CAM tampering attacks: experiment pipeline
#
# Reproduces the result files of the article: three-class detection on VeReMi Extension with a vehicle-level
# split, five seeds, recall per attack type, feature importance and ablation, and single-CAM latency.
# Run once per stream view:  IDS_STREAM=sender_id  (oracle view)  and  IDS_STREAM=pseudo_id  (receiver view).
# Input: one CSV of VeReMi Extension messages (path in IDS_SRC or CONFIG["csv"]) with the columns listed in NEED.

# %%
import os, sys, time, json, platform, warnings
warnings.filterwarnings('ignore'); os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
import numpy as np, pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, confusion_matrix,
                             roc_auc_score, average_precision_score)
from sklearn.utils.class_weight import compute_class_weight
import sklearn, xgboost
from xgboost import XGBClassifier

CONFIG = {
    'csv': os.environ.get('IDS_SRC', 'data/veremi_extension.csv'),
    'class_map': {0: 'normal', 1: 'cam_tampering', 2: 'cam_tampering', 3: 'cam_tampering', 4: 'cam_tampering',
                  5: 'cam_tampering', 6: 'cam_tampering', 7: 'cam_tampering', 8: 'cam_tampering',
                  16: 'sybil', 17: 'sybil', 18: 'sybil', 19: 'sybil'},
    'keep_labels': ['normal', 'cam_tampering', 'sybil'],
    'vehicles_per_class': int(os.environ.get('IDS_VPC', 900)),
    'plaus': {'speed_max_ms': 40., 'accel_max_mss': 8., 'pos_jump_max_m': 50.},
    'spatial_bin_m': 300., 'test_size': 0.20,
    'rf_grid': {'n_estimators': [100, 150], 'max_depth': [18, 24], 'max_features': [0.5, 0.7], 'min_samples_leaf': [2, 3]},
    'RF_DEFAULT': {'max_depth': 24, 'max_features': 0.7, 'min_samples_leaf': 2, 'n_estimators': 150},
    'RETUNE': os.environ.get('IDS_RETUNE', '1') == '1',     # False = use RF_DEFAULT (much faster)
    'dt': dict(max_depth=16, min_samples_leaf=3, min_samples_split=10),
    'knn': dict(n_neighbors=11, weights='distance'),
    'xgb': dict(n_estimators=int(os.environ.get('IDS_XGB_N', 300)), max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8),
    'latency_budget_ms': 50., 'latency_n': 2000, 'latency_warmup': 200,
    'SEEDS': [42, 7, 123, 2024, 99],
    # 'sender_id' = physical transmitter (oracle view) | 'pseudo_id' = broadcast pseudonym (receiver view)
    'stream_key': os.environ.get('IDS_STREAM', 'sender_id'),
    'neighbor_slice_s': 1.0,      # None = whole recording
    'wrap_heading': True,
}
SUFFIX = '_pseudo' if CONFIG['stream_key'] == 'pseudo_id' else '_oracle'
OUT = 'results'; os.makedirs(OUT, exist_ok=True)
LABELS = CONFIG['keep_labels']; LABEL_ID = {n: i for i, n in enumerate(LABELS)}; NORMAL_ID = LABEL_ID['normal']
CLASS_NAMES = ['Normal', 'CAM Tampering', 'Sybil']
FEATURES = ['speed', 'acceleration', 'speed_diff', 'acceleration_diff', 'position_jump', 'heading_change', 'delta_time',
            'trajectory_consistency_score', 'speed_plausibility', 'acceleration_plausibility', 'neighbor_count',
            'avg_neighbor_speed', 'relative_speed', 'neighbor_agreement_score', 'trust_score', 'anomaly_score',
            'sudden_behavior_flag']
SCALED = {'KNN', 'Naive Bayes'}
_LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); _LOG.append(s)
def show(title, df):
    log('\n=== ' + title + ' ==='); log(df.to_string()); df.to_csv(f"{OUT}/{title.split(':')[0].strip().replace(' ', '_').lower()}{SUFFIX}.csv")

log(f"stream_key={CONFIG['stream_key']} | neighbor_slice_s={CONFIG['neighbor_slice_s']} | outputs -> {OUT}/*{SUFFIX}.csv")

# %% [markdown]
# ### Hardware and versions

# %%
hw = {'platform': platform.platform(), 'processor': platform.processor(), 'machine': platform.machine(),
      'logical_cpus': os.cpu_count(), 'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__,
      'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__}
try:
    import psutil
    hw['physical_cores'] = psutil.cpu_count(logical=False); hw['ram_gb'] = round(psutil.virtual_memory().total / 2**30, 1)
    try: hw['cpu_max_mhz'] = psutil.cpu_freq().max
    except Exception: pass
except Exception: hw['psutil'] = 'not installed (pip install psutil) - add CPU model and RAM by hand'
log('\n=== HARDWARE / VERSIONS ==='); [log(f'  {k}: {v}') for k, v in hw.items()]
log('  >>> Also write down the exact CPU model name (Task Manager > Performance > CPU).')

# %% [markdown]
# ### Feature builder (labels stay attached to their rows)

# %%
def add_neighbors(df, key, cfg=CONFIG):
    """Spatial features over ALL loaded rows: same 300 m bin and (if set) same time slice."""
    B = cfg['spatial_bin_m']; sl = cfg['neighbor_slice_s']
    ks = [np.floor(df['pos_x'] / B).astype('int64').rename('_bx'), np.floor(df['pos_y'] / B).astype('int64').rename('_by')]
    if sl: ks.append(np.floor(df['time'] / sl).astype('int64').rename('_ts'))
    g = df.groupby(ks, sort=False)
    out = df.copy()
    out['neighbor_count'] = ((g[key].transform('nunique') if sl else g[key].transform('count')) - 1).clip(lower=0)
    msb = g['speed'].transform('mean'); out['avg_neighbor_speed'] = msb; out['relative_speed'] = out['speed'] - msb
    out['neighbor_agreement_score'] = np.exp(-np.abs(out['relative_speed']) / msb.where(msb > 1., 1.)).clip(0, 1)
    return out

def stream_features(df, key, cfg=CONFIG):
    """Temporal + plausibility features per message stream. Every label column in df is carried along untouched."""
    out = df.copy(); out['acceleration'] = out['acceleration'].abs()
    out = out.sort_values([key, 'time'], kind='mergesort').reset_index(drop=True)
    g = out.groupby(key, sort=False)
    for c, s in [('speed_diff', 'speed'), ('acceleration_diff', 'acceleration'), ('heading_change', 'heading'), ('delta_time', 'time')]:
        out[c] = g[s].diff()
    if cfg['wrap_heading']: out['heading_change'] = (out['heading_change'] + np.pi) % (2 * np.pi) - np.pi
    out['position_jump'] = np.sqrt(g['pos_x'].diff() ** 2 + g['pos_y'].diff() ** 2)
    if key == 'sender_id':      # oracle view: first message of a stream gets zero differences
        for c in ['speed_diff', 'acceleration_diff', 'heading_change', 'delta_time', 'position_jump']: out[c] = out[c].fillna(0)
    out['speed_plausibility'] = (out['speed'] <= cfg['plaus']['speed_max_ms']).astype(int)
    out['acceleration_plausibility'] = (out['acceleration'] <= cfg['plaus']['accel_max_mss']).astype(int)
    ej = out['speed'] * out['delta_time'].clip(lower=0.01); den = ej.where(ej > 1., 1.)
    out['trajectory_consistency_score'] = np.exp(-np.abs(out['position_jump'] - ej) / den).clip(0, 1)
    pjs = np.exp(-out['position_jump'] / cfg['plaus']['pos_jump_max_m']).clip(0, 1)
    out['trust_score'] = (0.25 * out['speed_plausibility'] + 0.25 * out['acceleration_plausibility'] + 0.25 * pjs +
                          0.15 * out['neighbor_agreement_score'] + 0.10 * out['trajectory_consistency_score']).clip(0, 1)
    out['anomaly_score'] = 1. - out['trust_score']
    return out

def fit_stats(train):
    """Everything that must come from TRAINING data only: flag thresholds and fill-in medians."""
    thr = {'sd': train['speed_diff'].abs().quantile(0.95), 'pj': train['position_jump'].quantile(0.95)}
    tmp = add_flag(train, thr)
    med = tmp[FEATURES].replace([np.inf, -np.inf], np.nan).median()
    return {'thr': thr, 'med': med}

def add_flag(d, thr):
    d = d.copy(); d['sudden_behavior_flag'] = ((d['speed_diff'].abs() > thr['sd']) | (d['position_jump'] > thr['pj'])).astype(int); return d

def prep(d, stats, feats=FEATURES):
    X = add_flag(d, stats['thr'])[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(stats['med']).fillna(0.)
    return X[feats]
log('Feature builder ready.')

# %% [markdown]
# ### Load VeReMi Extension, 3-class mapping, neighbour features on all loaded rows

# %%
NEED = ['type', 'sendTime', 'sender', 'senderPseudo', 'class', 'posx', 'posy', 'spdx', 'spdy', 'aclx', 'acly', 'hedx', 'hedy']
if not os.path.exists(CONFIG['csv']): raise FileNotFoundError(CONFIG['csv'])
t0 = time.time(); raw = pd.read_csv(CONFIG['csv'], usecols=NEED); raw = raw[raw['type'] == 4]
raw['label_name'] = raw['class'].map(CONFIG['class_map']); raw = raw[raw['label_name'].isin(LABELS)].reset_index(drop=True)
log(f"Loaded {len(raw):,} rows in {time.time()-t0:.0f}s | {raw['label_name'].value_counts().to_dict()} | vehicles {raw['sender'].nunique():,}")
std = pd.DataFrame({'sender_id': raw['sender'].values, 'pseudo_id': raw['senderPseudo'].values, 'time': raw['sendTime'].values,
                    'pos_x': raw['posx'].values, 'pos_y': raw['posy'].values,
                    'speed': np.sqrt(raw['spdx'].values ** 2 + raw['spdy'].values ** 2),
                    'acceleration': np.sqrt(raw['aclx'].values ** 2 + raw['acly'].values ** 2),
                    'heading': np.arctan2(raw['hedy'].values, raw['hedx'].values),
                    'code': raw['class'].values.astype(int), 'label': raw['label_name'].map(LABEL_ID).values.astype(int)})
dup = std.duplicated(['pseudo_id', 'time', 'pos_x', 'pos_y']).mean()
log(f"Exact duplicate messages (same pseudonym, time, position): {100*dup:.2f}% of rows" + ("" if dup > 0.001 else ''))
KEY = CONFIG['stream_key']
std = add_neighbors(std, KEY)
sender_label = std.groupby('sender_id')['label'].first()
vehicles_by_label = {i: sender_label[sender_label == i].index.values for i in range(len(LABELS))}
del raw

def make_split(seed):
    """Sample 900 vehicles per class, build stream features, vehicle-level 80/20 split, training-only statistics."""
    rng = np.random.RandomState(seed)
    keep = np.concatenate([rng.choice(v, min(CONFIG['vehicles_per_class'], len(v)), replace=False) for v in vehicles_by_label.values()])
    f = stream_features(std[std['sender_id'].isin(keep)], KEY)
    r = np.random.RandomState(seed); sv = f['sender_id'].unique().copy(); r.shuffle(sv)
    te = f['sender_id'].isin(set(sv[:int(CONFIG['test_size'] * len(sv))]))
    dtr, dte = f[~te], f[te]; st = fit_stats(dtr)
    S = {'dtr': dtr, 'dte': dte, 'stats': st, 'Xtr': prep(dtr, st), 'ytr': dtr['label'].astype(int), 'Xte': prep(dte, st), 'yte': dte['label'].astype(int)}
    S['sc'] = StandardScaler().fit(S['Xtr'])
    w = compute_class_weight('balanced', classes=np.arange(len(LABELS)), y=S['ytr']); S['cw'] = dict(zip(range(len(LABELS)), w))
    assert not set(dtr['sender_id']) & set(dte['sender_id']), 'vehicle leak between train and test'
    return S

def make_models(seed, cw, rf_params):
    return {'Decision Tree': DecisionTreeClassifier(**CONFIG['dt'], class_weight=cw, random_state=seed),
            'Random Forest': RandomForestClassifier(**rf_params, class_weight=cw, n_jobs=-1, random_state=seed),
            'XGBoost': XGBClassifier(**CONFIG['xgb'], n_jobs=-1, random_state=seed, eval_metric='mlogloss', tree_method='hist'),
            'KNN': KNeighborsClassifier(**CONFIG['knn']), 'Naive Bayes': GaussianNB()}

def fit_all(S, seed, rf_params, feats=FEATURES, only=None):
    ms = make_models(seed, S['cw'], rf_params); out = {}
    for n, m in ms.items():
        if only and n not in only: continue
        Xt = S['Xtr'][feats]; Xt = StandardScaler().fit(Xt).transform(Xt) if n in SCALED else Xt
        if n == 'XGBoost': m.fit(Xt, S['ytr'], sample_weight=S['ytr'].map(S['cw']).values)
        else: m.fit(Xt, S['ytr'])
        out[n] = m
    return out

def X_for(name, X, S, feats=FEATURES):
    return StandardScaler().fit(S['Xtr'][feats]).transform(X[feats]) if name in SCALED else X[feats]

SEED = CONFIG['SEEDS'][0]; S0 = make_split(SEED)
log(f"Seed {SEED}: train {S0['Xtr'].shape}, test {S0['Xte'].shape} | train class counts {dict(S0['ytr'].value_counts().sort_index())}")
chk = pd.concat([S0['dtr'], S0['dte']]).groupby('label').apply(lambda s: pd.Series({
    'vehicles': s['sender_id'].nunique(), 'pseudonyms': s['pseudo_id'].nunique(), 'rows': len(s),
    'median_delta_time_s': round(s['delta_time'].median(), 3), 'p10_delta_time_s': round(s['delta_time'].quantile(.1), 3),
    'mean_neighbor_count': round(s['neighbor_count'].mean(), 2)}))
chk.index = CLASS_NAMES; show('Dataset check: streams and timing per class', chk)


# %% [markdown]
# ### Random Forest tuning with vehicle-grouped folds

# %%
RF_BEST = dict(CONFIG['RF_DEFAULT'])
if CONFIG['RETUNE']:
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    gs = GridSearchCV(RandomForestClassifier(class_weight=S0['cw'], n_jobs=-1, random_state=SEED), CONFIG['rf_grid'], scoring='f1_macro',
                      cv=cv.split(S0['Xtr'], S0['ytr'], groups=S0['dtr']['sender_id'].values), n_jobs=1)
    gs.fit(S0['Xtr'], S0['ytr']); RF_BEST = gs.best_params_
    log(f"Grouped-CV grid search: best {RF_BEST}, CV macro-F1 {gs.best_score_:.4f}")
    show('RF grid search: all configurations', pd.DataFrame(gs.cv_results_)[['params', 'mean_test_score', 'std_test_score']].sort_values('mean_test_score', ascending=False).round(4))
log(f"RF config in use: {RF_BEST}")

# %% [markdown]
# ### In-distribution results (seed 42): overall, per class, confusion matrices, per attack code

# %%
models = fit_all(S0, SEED, RF_BEST)
rows = []; preds = {}; pc = {}
for n, m in models.items():
    yp = m.predict(X_for(n, S0['Xte'], S0)); preds[n] = yp; y = S0['yte']
    rows.append({'Model': n, 'accuracy': accuracy_score(y, yp), 'macro_f1': f1_score(y, yp, average='macro'),
                 'weighted_f1': f1_score(y, yp, average='weighted'), 'precision_m': precision_score(y, yp, average='macro', zero_division=0),
                 'recall_m': recall_score(y, yp, average='macro')})
    pc[n] = dict(zip([f'{c} {k}' for k in ['P', 'R', 'F1'] for c in CLASS_NAMES],
                     list(precision_score(y, yp, average=None, zero_division=0)) + list(recall_score(y, yp, average=None)) + list(f1_score(y, yp, average=None))))
    cm = pd.DataFrame(confusion_matrix(y, yp, labels=[0, 1, 2]), index=['true ' + c for c in CLASS_NAMES], columns=['pred ' + c for c in CLASS_NAMES])
    show(f'Confusion matrix {n}: seed 42', cm)
resdf = pd.DataFrame(rows).set_index('Model').round(4); show('In-distribution results: seed 42', resdf)
show('Per-class P R F1: all models seed 42', pd.DataFrame(pc).T.round(4))
best = resdf['macro_f1'].idxmax(); log(f"Best in-distribution model (seed 42): {best}")
codes = S0['dte']['code'].values
show('Recall per VeReMi attack code: seed 42', pd.DataFrame({n: pd.Series({c: float((preds[n][codes == c] == S0['yte'].values[codes == c]).mean()) for c in sorted(np.unique(codes))}) for n in models}).round(4)
     .assign(test_rows=pd.Series(codes).value_counts().sort_index()))
imp = (100 * pd.Series(models['Random Forest'].feature_importances_, index=FEATURES)).sort_values(ascending=False).round(2)
show('RF Gini importance percent', imp.to_frame('importance_%'))
sub = np.random.RandomState(0).choice(len(S0['Xte']), min(20000, len(S0['Xte'])), replace=False)
pi = permutation_importance(models['XGBoost'], S0['Xte'].iloc[sub], S0['yte'].iloc[sub], scoring='f1_macro', n_repeats=3, random_state=0, n_jobs=1)
show('XGBoost permutation importance: drop in macro-F1', pd.DataFrame({'mean_drop': pi.importances_mean, 'std': pi.importances_std}, index=FEATURES).sort_values('mean_drop', ascending=False).round(4))

# %% [markdown]
# ### Latency (200 warm-up calls, 2,000 timed calls; single-thread and as-trained)

# %%
def bench(m, Xa):
    idx = np.random.RandomState(0).choice(len(Xa), min(CONFIG['latency_n'], len(Xa)), replace=False)
    for i in idx[:CONFIG['latency_warmup']]: m.predict(Xa[i:i + 1])
    ts = []
    for i in idx:
        r = Xa[i:i + 1]; t = time.perf_counter(); m.predict(r); ts.append((time.perf_counter() - t) * 1000)
    return np.percentile(ts, [50, 95, 99])
lat = []
for n, m in models.items():
    Xa = np.asarray(X_for(n, S0['Xte'], S0))
    for mode in ['n_jobs=1', 'as trained']:
        if mode == 'n_jobs=1':
            if not hasattr(m, 'n_jobs'): continue
            old = m.get_params().get('n_jobs'); m.set_params(n_jobs=1)
        p = bench(m, Xa)
        if mode == 'n_jobs=1': m.set_params(n_jobs=old)
        lat.append({'Model': n, 'threads': mode, 'median_ms': p[0], 'p95_ms': p[1], 'p99_ms': p[2], 'p99_under_50ms': bool(p[2] < CONFIG['latency_budget_ms'])})
show('Latency: single-CAM predict', pd.DataFrame(lat).set_index(['Model', 'threads']).round(3))
import pickle
show('Model size: pickled bytes', pd.Series({n: len(pickle.dumps(m)) for n, m in models.items()}).to_frame('bytes'))


# %% [markdown]
# ### Five seeds for every model

# %%
ms_rows = []
for sd in CONFIG['SEEDS']:
    S = S0 if sd == SEED else make_split(sd); ms = models if sd == SEED else fit_all(S, sd, RF_BEST)
    for n, m in ms.items():
        yp = m.predict(X_for(n, S['Xte'], S))
        ms_rows.append({'Model': n, 'seed': sd, 'acc': accuracy_score(S['yte'], yp), 'macro_f1': f1_score(S['yte'], yp, average='macro')})
    log(f'  seed {sd} done')
msdf = pd.DataFrame(ms_rows); msdf.to_csv(f'{OUT}/multiseed_per_seed{SUFFIX}.csv', index=False)
show('Five seeds: mean and std (population std)', msdf.drop(columns='seed').groupby('Model').agg(['mean', lambda s: s.std(ddof=0)]).rename(columns={'<lambda_0>': 'std'}).round(4))
piv = msdf.pivot(index='seed', columns='Model', values='macro_f1')
show('Paired per-seed macro-F1: for XGBoost minus RF and RF minus DT', piv.assign(XGB_minus_RF=piv['XGBoost'] - piv['Random Forest'], RF_minus_DT=piv['Random Forest'] - piv['Decision Tree']).round(4))


# %% [markdown]
# ### Feature ablation: remove `delta_time` and the features derived from it

# %%
ABL = {'all 17 features': FEATURES,
       'without delta_time': [f for f in FEATURES if f != 'delta_time'],
       'without delta_time and everything derived from it': [f for f in FEATURES if f not in ('delta_time', 'trajectory_consistency_score', 'trust_score', 'anomaly_score')]}
ab = []
for tag, feats in ABL.items():
    ms = fit_all(S0, SEED, RF_BEST, feats, only={'Decision Tree', 'XGBoost'})
    for n, m in ms.items():
        ab.append({'features': tag, 'Model': n, 'in_dist_macro_f1': f1_score(S0['yte'], m.predict(X_for(n, S0['Xte'], S0, feats)), average='macro')})
show('Ablation: delta_time removed (seed 42)', pd.DataFrame(ab).set_index(['features', 'Model']).round(4))


# %% [markdown]
# ### Save run information

# %%
json.dump({'config': {k: v for k, v in CONFIG.items() if k not in ('class_map',)}, 'hardware': hw, 'rf_best': RF_BEST},
          open(f'{OUT}/run_info{SUFFIX}.json', 'w'), indent=1, default=str)
open(f'{OUT}/summary{SUFFIX}.txt', 'w', encoding='utf-8').write('\n'.join(_LOG))
log(f"\nDONE. Results are in '{OUT}/'.")
