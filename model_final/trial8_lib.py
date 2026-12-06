# trial8_lib.py - dibuat otomatis dari sel bertanda %%lib di notebook TRIAL_8. Jangan diedit manual.


# ---- Impor & konstanta bersama (notebook + proses training) ----
import os, sys, json, time, hashlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn')
warnings.filterwarnings('ignore', category=FutureWarning)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
from scipy.signal import welch
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import confusion_matrix, roc_auc_score
tf.get_logger().setLevel('ERROR')
for _g in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(_g, True)   # notebook dan proses training berbagi GPU
    except RuntimeError:
        pass

# Spesifikasi data
FS, N_TIMESTEPS, N_CHANNELS = 100, 976, 132
CLASS_NAMES = ['Healthy', "Parkinson's", 'Others (DD)']
TASKS = ['Relaxed1', 'Relaxed2', 'RelaxedTask1', 'RelaxedTask2', 'StretchHold', 'HoldWeight',
         'DrinkGlas', 'CrossArms', 'TouchNose', 'Entrainment1', 'Entrainment2']
TASK_GROUP = {'Istirahat': TASKS[0:4], 'Postural': TASKS[4:6], 'Gerak': TASKS[6:11]}
CHANNELS = [f'{t}_{w}_{s}_{a}' for t in TASKS for w in ['LeftWrist', 'RightWrist']
            for s in ['Accelerometer', 'Gyroscope'] for a in 'XYZ']
CH_IDX = {'all': np.arange(N_CHANNELS),
          'acc': np.array([i for i, n in enumerate(CHANNELS) if 'Accelerometer' in n]),
          'gyro': np.array([i for i, n in enumerate(CHANNELS) if 'Gyroscope' in n])}
MODES = {'fusion': 'A. Sinyal + ekstraksi ciri', 'signal': 'B. Sinyal saja', 'feature': 'C. Ekstraksi ciri saja'}
SENSORS = {'all': 'Gabungan (aksel + giro)', 'acc': 'Akselerometer', 'gyro': 'Giroskop'}
BIN_TASKS = {'pd_hc': {'name': 'PD vs HC', 'keep': [0, 1], 'neg': 0, 'classes': ['Healthy', "Parkinson's"]},
             'pd_dd': {'name': 'PD vs DD', 'keep': [1, 2], 'neg': 2, 'classes': ['Others (DD)', "Parkinson's"]}}

# Pengaturan training (bisa ditimpa di sel Konfigurasi)
BATCH_SIZE, MAX_EPOCHS, PATIENCE = 32, 80, 15
VERBOSE = 1                          # 1 = progress bar per epoch (bar hijau di Colab); 0 = diam

def selection_score(m):
    """Kriteria pemilihan model di data validasi: rata-rata macro recall dan macro ROC-AUC."""
    return 0.5 * m['recall'] + 0.5 * m['auc']


def extract_features(X):
    out = []
    for i0 in range(0, len(X), 64):
        x = np.transpose(X[i0:i0 + 64], (0, 2, 1)).astype(np.float64)
        f, P = welch(x, fs=FS, nperseg=100, axis=-1)
        band = (f >= 1) & (f <= 19)
        feats = [np.log10(P[..., band] + 1e-10)]
        for seg in np.array_split(x, 4, axis=-1):
            feats += [seg.std(-1, keepdims=True), np.abs(seg).max(-1, keepdims=True),
                      np.log10((seg ** 2).sum(-1, keepdims=True) + 1e-10)]
        zcr = (np.diff(np.signbit(x), axis=-1) != 0).mean(-1, keepdims=True)
        Pn = P[..., band] / (P[..., band].sum(-1, keepdims=True) + 1e-12)
        dom = f[band][np.argmax(P[..., band], axis=-1)][..., None]
        ent = -(Pn * np.log(Pn + 1e-12)).sum(-1, keepdims=True)
        trem = (f >= 3.5) & (f <= 7.5)
        ratio = P[..., trem].sum(-1, keepdims=True) / (P[..., band].sum(-1, keepdims=True) + 1e-12)
        out.append(np.concatenate(feats + [zcr, dom, ent, ratio], axis=-1).astype(np.float32))
    return np.concatenate(out)

FEAT_NAMES_PER_CH = [f'psd_{h}Hz' for h in range(1, 20)] + \
    [f'seg{s}_{k}' for s in range(1, 5) for k in ['std', 'maxabs', 'logenergy']] + \
    ['zcr', 'dom_freq', 'spec_entropy', 'tremor_ratio']
N_FEAT_PER_CH = len(FEAT_NAMES_PER_CH)

def feature_matrix(F3, sensor='all'):
    return F3[:, CH_IDX[sensor], :].reshape(len(F3), -1)

def feature_names(sensor='all'):
    return [f'{CHANNELS[c]}__{fn}' for c in CH_IDX[sensor] for fn in FEAT_NAMES_PER_CH]

class FeaturePrep:
    """StandardScaler + SelectKBest (ANOVA F), di-fit hanya pada train."""
    def __init__(self, k):
        self.k = k
    def fit(self, F, y):
        self.scaler = StandardScaler().fit(F)
        Z = np.clip(self.scaler.transform(F), -6, 6)
        k = F.shape[1] if self.k in ('all', None) else min(int(self.k), F.shape[1])
        self.selector = SelectKBest(f_classif, k=k).fit(np.nan_to_num(Z), y)
        return self
    def transform(self, F):
        return self.selector.transform(np.nan_to_num(np.clip(self.scaler.transform(F), -6, 6))).astype(np.float32)


FSEQ_BANDS = [(1, 3), (3, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 15), (15, 19)]
FSEQ_NAMES = [f'daya_{a}-{b}Hz' for a, b in FSEQ_BANDS] + ['log_rms', 'entropi_spektral', 'frek_dominan']
FSEQ_HOP = 32
FRAME_LENS = [128, 256]

def extract_feature_sequence(X, frame_len, hop=FSEQ_HOP):
    """X: (N, 976, 132) sinyal mentah -> (N, jumlah_frame, 132, 11)."""
    starts = np.arange(0, N_TIMESTEPS - frame_len + 1, hop)
    hann = np.hanning(frame_len)
    freqs = np.fft.rfftfreq(frame_len, 1 / FS)
    masks = [(freqs >= a) & ((freqs < b) if b < 19 else (freqs <= b)) for a, b in FSEQ_BANDS]
    sel = (freqs >= 1) & (freqs <= 19)
    out = np.zeros((len(X), len(starts), N_CHANNELS, len(FSEQ_NAMES)), np.float32)
    for i0 in range(0, len(X), 32):
        x = np.transpose(X[i0:i0 + 32], (0, 2, 1)).astype(np.float64)          # (n, 132, 976)
        for fi, s in enumerate(starts):
            seg = x[..., s:s + frame_len]
            seg = seg - seg.mean(-1, keepdims=True)
            P = np.abs(np.fft.rfft(seg * hann, axis=-1)) ** 2
            bands = [np.log10(P[..., m].sum(-1) + 1e-10) for m in masks]
            Ps = P[..., sel]; Pn = Ps / (Ps.sum(-1, keepdims=True) + 1e-12)
            ent = -(Pn * np.log(Pn + 1e-12)).sum(-1)
            dom = freqs[sel][np.argmax(Ps, axis=-1)]
            rms = np.log10(seg.std(-1) + 1e-8)
            out[i0:i0 + 32, fi] = np.stack(bands + [rms, ent, dom], axis=-1)
    return out

_FSEQ_CACHE = {}
def get_fseq(split, frame_len):
    key = (split, frame_len)
    if key not in _FSEQ_CACHE:
        path = os.path.join(OUT_DIR, f'fseq_{split}_{frame_len}.npy')
        if os.path.exists(path):
            _FSEQ_CACHE[key] = np.load(path)
        else:
            _FSEQ_CACHE[key] = extract_feature_sequence(RAW[split], frame_len); np.save(path, _FSEQ_CACHE[key])
    return _FSEQ_CACHE[key]

class FeatSeqPrep:
    """Standarisasi tiap dimensi ciri (mean/std dari train, semua frame) + seleksi ANOVA pada rata-rata antar frame."""
    def __init__(self, k):
        self.k = k
    def fit(self, S, y):
        Z = S.reshape(len(S), S.shape[1], -1)
        self.mu = Z.mean(axis=(0, 1)); self.sd = np.maximum(Z.std(axis=(0, 1)), 1e-6)
        Zs = np.clip((Z - self.mu) / self.sd, -6, 6)
        k = Zs.shape[2] if self.k in ('all', None, 0) else min(int(self.k), Zs.shape[2])
        F, _ = f_classif(Zs.mean(1), y)
        self.idx = np.sort(np.argsort(np.nan_to_num(F))[::-1][:k])
        return self
    def transform(self, S):
        Z = S.reshape(len(S), S.shape[1], -1)
        return np.clip((Z - self.mu) / self.sd, -6, 6)[:, :, self.idx].astype(np.float32)


def compute_metrics(y_true, y_prob, class_names=CLASS_NAMES, pos=1):
    K = len(class_names); labels = list(range(K))
    y_pred = np.argmax(y_prob, axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum(); rows = []
    for i in labels:
        TP = cm[i, i]; FN = cm[i].sum() - TP; FP = cm[:, i].sum() - TP; TN = total - TP - FN - FP
        rec = TP / (TP + FN) if TP + FN else 0.0
        spec = TN / (TN + FP) if TN + FP else 0.0
        prec = TP / (TP + FP) if TP + FP else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({'Kelas': class_names[i], 'Recall': rec, 'Specificity': spec, 'Precision': prec, 'F1': f1, 'n': int(cm[i].sum())})
    pc = pd.DataFrame(rows)
    try:
        auc = roc_auc_score(y_true, y_prob[:, 1]) if K == 2 else \
            roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro', labels=labels)
    except ValueError:
        auc = float('nan')
    m = {'acc': np.trace(cm) / total, 'recall': pc['Recall'].mean(), 'specificity': pc['Specificity'].mean(),
         'precision': pc['Precision'].mean(), 'f1': pc['F1'].mean(), 'auc': auc,
         'pd_sens': pc.loc[pos, 'Recall'], 'pd_spec': pc.loc[pos, 'Specificity'],
         'pd_prec': pc.loc[pos, 'Precision'], 'pd_f1': pc.loc[pos, 'F1'], 'cm': cm, 'per_class': pc}
    m['score'] = selection_score(m)
    return m

def balanced_logloss(y_true, y_prob):
    p = np.clip(y_prob[np.arange(len(y_true)), y_true], 1e-7, 1)
    return float(np.mean([-np.log(p[y_true == c]).mean() for c in np.unique(y_true)]))

METRIC_COLS = ['acc', 'recall', 'specificity', 'precision', 'f1', 'auc', 'pd_sens', 'pd_spec', 'score']
MAIN_METRICS = ['acc', 'recall', 'specificity', 'precision', 'f1', 'auc']        # metrik yang diusulkan
METRIC_NAMES = {'acc': 'Accuracy', 'recall': 'Recall', 'specificity': 'Specificity', 'precision': 'Precision',
                'f1': 'F1', 'auc': 'ROC-AUC', 'pd_sens': 'Sens. PD', 'pd_spec': 'Spes. PD', 'pd_prec': 'Prec. PD',
                'pd_f1': 'F1 PD', 'score': 'Skor seleksi'}


def normalize(X_tr, X_ev_list, mode='global'):
    if mode == 'instance':
        f = lambda X: ((X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-7)).astype(np.float32)
        return f(X_tr), [f(X) for X in X_ev_list], {'mode': 'instance'}
    mu = X_tr.mean(axis=(0, 1)); sd = np.maximum(X_tr.std(axis=(0, 1)), 1e-7)
    f = lambda X: ((X - mu) / sd).astype(np.float32)
    return f(X_tr), [f(X) for X in X_ev_list], {'mode': 'global', 'mu': mu, 'sd': sd}

def apply_norm(X, stats):
    if stats['mode'] == 'instance':
        return normalize(X, [], 'instance')[0]
    return ((X - stats['mu']) / stats['sd']).astype(np.float32)

def eff_win(win, T):
    """Panjang window efektif: 0 atau >= T berarti seluruh sekuens."""
    return T if (not win or win >= T) else int(win)

def window_starts(win, T=N_TIMESTEPS):
    win = eff_win(win, T)
    if win >= T:
        return [0]
    s = list(range(0, T - win + 1, max(1, win // 4) if T < N_TIMESTEPS else max(32, win // 4)))
    if s[-1] != T - win:
        s.append(T - win)
    return s

def crops_per_epoch(win, T=N_TIMESTEPS):
    return 1 if eff_win(win, T) >= T else max(2, int(round(T / win)))

def make_train_ds(Xn, F, y, hp, seed, cw):
    n, T = len(y), Xn.shape[1]
    win = eff_win(hp.get('win', 0), T)
    with tf.device('/CPU:0'):
        Xt = tf.constant(Xn)
        Ft = tf.constant(F) if F is not None else None
        Yt = tf.constant(tf.keras.utils.to_categorical(y, len(cw)), dtype=tf.float32)
        Wt = tf.constant(np.array([cw[c] for c in y], dtype=np.float32))
    idx = np.repeat(np.arange(n), crops_per_epoch(win, T))
    scale, noise = float(hp.get('aug_scale', 0.0)), float(hp.get('aug_noise', 0.0))

    def _map(i):
        x = Xt[i]
        if win < T:
            s = tf.random.uniform([], 0, T - win + 1, dtype=tf.int32)
            x = x[s:s + win]
        if scale > 0:
            x = x * tf.random.uniform([], 1 - scale, 1 + scale)
        if noise > 0:
            x = x + tf.random.normal(tf.shape(x), stddev=noise)
        inp = {'sig': x}
        if Ft is not None:
            inp['feat'] = Ft[i]
        return inp, Yt[i], Wt[i]

    ds = tf.data.Dataset.from_tensor_slices(idx).shuffle(len(idx), seed=seed, reshuffle_each_iteration=True)
    return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def predict_subjects(model, Xn, F, win, chunk=256, per_window=False):
    """Prediksi per subjek = rata-rata probabilitas semua window."""
    T = Xn.shape[1]; w = eff_win(win, T); probs = []
    for s in window_starts(win, T):
        out = []
        for i0 in range(0, len(Xn), chunk):
            inp = {'sig': tf.constant(Xn[i0:i0 + chunk, s:s + w])}
            if F is not None:
                inp['feat'] = tf.constant(F[i0:i0 + chunk])
            out.append(model(inp, training=False).numpy())
        probs.append(np.concatenate(out))
    return np.stack(probs, 1) if per_window else np.mean(probs, axis=0)


def tcn_residual_block(x, filters, kernel_size, dilation, dropout):
    h = x
    for d in (dilation, dilation * 2):
        h = layers.Conv1D(filters, kernel_size, padding='causal', dilation_rate=d)(h)
        h = layers.BatchNormalization()(h)
        h = layers.LeakyReLU(0.1)(h)
        h = layers.SpatialDropout1D(dropout)(h)
    shortcut = layers.Conv1D(filters, 1, padding='same')(x)
    return layers.Add()([h, shortcut])

def build_model(arch, n_channels, hp, seq_len, n_feat=0, n_classes=3):
    sig = layers.Input(shape=(seq_len, n_channels), name='sig'); inputs = {'sig': sig}; x = sig
    if arch in ('tcn', 'hybrid'):
        x = tcn_residual_block(x, hp['tcn_filters'], hp['kernel_size'], hp['dilation'], hp['dropout'])
        if hp.get('pool', 1) > 1:
            x = layers.MaxPooling1D(hp['pool'])(x)
    if arch in ('bilstm', 'hybrid'):
        for _ in range(2):
            x = layers.Bidirectional(layers.LSTM(hp['lstm_units'], return_sequences=True))(x)
            x = layers.Dropout(hp['dropout'])(x)
    parts = [layers.GlobalAveragePooling1D(name='gap')(x)]
    if n_feat > 0:
        f = layers.Input(shape=(n_feat,), name='feat'); inputs['feat'] = f
        h = layers.Dropout(hp['dropout'])(f)
        h = layers.Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-3))(h)
        h = layers.Dropout(hp['dropout'])(h)
        parts.append(h)
    x = parts[0] if len(parts) == 1 else layers.Concatenate(name='gabung')(parts)
    x = layers.Dense(32, activation='relu')(x)
    out = layers.Dense(n_classes, activation='softmax', name='softmax')(x)
    model = keras.Model(inputs, out, name=arch)
    model.compile(optimizer=keras.optimizers.Adam(hp['lr'], clipnorm=1.0),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=hp.get('label_smoothing', 0.0)),
                  weighted_metrics=['accuracy'])
    return model


class SubjectVal(keras.callbacks.Callback):
    def __init__(self, Xv, Fv, yv, win, class_names):
        super().__init__(); self.Xv, self.Fv, self.yv, self.win, self.cn = Xv, Fv, yv, win, class_names
    def on_epoch_end(self, epoch, logs=None):
        p = predict_subjects(self.model, self.Xv, self.Fv, self.win)
        m = compute_metrics(self.yv, p, self.cn)
        logs['val_bloss'] = balanced_logloss(self.yv, p)
        logs['val_recall'], logs['val_auc'] = float(m['recall']), float(m['auc'])

def to_bin(y, task):
    """Subjek dua kelas untuk tugas biner; Parkinson = 1."""
    m = np.isin(y, BIN_TASKS[task]['keep']); return m, (y[m] == 1).astype(np.int32)

def class_weights(y, K):
    return dict(enumerate(compute_class_weight('balanced', classes=np.arange(K), y=y)))

def make_data(data_id):
    """'main' | 'bin:<tugas>' | 'cv:<tugas>:<fold 1-5>'  ->  dict data train/validasi (+ fold test untuk CV)."""
    if data_id == 'main':
        return dict(Xtr=RAW['train'], F3tr=FEAT['train'], ytr=Y['train'], Xva=RAW['val'], F3va=FEAT['val'], yva=Y['val'],
                    split_tr='train', split_va='val', cw=class_weights(Y['train'], 3))
    kind, task, *rest = data_id.split(':')
    if kind == 'bin':
        mtr, ytr = to_bin(Y['train'], task); mva, yva = to_bin(Y['val'], task)
        return dict(Xtr=RAW['train'][mtr], F3tr=FEAT['train'][mtr], ytr=ytr, Xva=RAW['val'][mva], F3va=FEAT['val'][mva], yva=yva,
                    split_tr=None, split_va=None, cw=class_weights(ytr, 2))
    if kind == 'cv':
        splits = ['train', 'val', 'test']
        m, yb = to_bin(np.concatenate([Y[s] for s in splits]), task)
        Xb = np.concatenate([RAW[s] for s in splits])[m]; Fb = np.concatenate([FEAT[s] for s in splits])[m]
        tr, te = list(StratifiedKFold(5, shuffle=True, random_state=42).split(Xb, yb))[int(rest[0]) - 1]
        tr_i, va_i = train_test_split(tr, test_size=0.15, stratify=yb[tr], random_state=42)
        return dict(Xtr=Xb[tr_i], F3tr=Fb[tr_i], ytr=yb[tr_i], Xva=Xb[va_i], F3va=Fb[va_i], yva=yb[va_i],
                    Xte=Xb[te], F3te=Fb[te], yte=yb[te], split_tr=None, split_va=None, cw=class_weights(yb[tr_i], 2))
    raise ValueError(data_id)

def prepare_inputs(sensor, hp, D):
    """Siapkan input train/val sesuai mode. Return Xtr, Xva, Ftr, Fva, meta preprocessing."""
    idx = CH_IDX[sensor]; meta = {'norm_stats': None, 'feat_prep': None, 'seq_prep': None}
    if hp.get('input') == 'fseq':
        Str = get_fseq(D['split_tr'], hp['frame_len'])[:, :, idx]; Sva = get_fseq(D['split_va'], hp['frame_len'])[:, :, idx]
        meta['seq_prep'] = FeatSeqPrep(hp.get('feat_k', 'all')).fit(Str, D['ytr'])
        return meta['seq_prep'].transform(Str), meta['seq_prep'].transform(Sva), None, None, meta
    Xtr, (Xva,), meta['norm_stats'] = normalize(D['Xtr'][:, :, idx], [D['Xva'][:, :, idx]], hp.get('norm', 'global'))
    Ftr = Fva = None
    if hp.get('feat_k', 0):
        meta['feat_prep'] = FeaturePrep(hp['feat_k']).fit(feature_matrix(D['F3tr'], sensor), D['ytr'])
        Ftr, Fva = meta['feat_prep'].transform(feature_matrix(D['F3tr'], sensor)), meta['feat_prep'].transform(feature_matrix(D['F3va'], sensor))
    return Xtr, Xva, Ftr, Fva, meta

def fit_eval(arch, sensor, hp, seed, save_path=None, data_id='main', class_names=CLASS_NAMES):
    keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    D = make_data(data_id); K = len(class_names)
    Xtr, Xva, Ftr, Fva, meta = prepare_inputs(sensor, hp, D)
    cw = D['cw'] if hp.get('class_weight', True) else {c: 1.0 for c in range(K)}
    seq_len = eff_win(hp.get('win', 0), Xtr.shape[1])
    model = build_model(arch, Xtr.shape[2], hp, seq_len, n_feat=0 if Ftr is None else Ftr.shape[1], n_classes=K)
    cbs = [SubjectVal(Xva, Fva, D['yva'], hp.get('win', 0), class_names),
           keras.callbacks.EarlyStopping(monitor='val_bloss', mode='min', patience=PATIENCE, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor='val_bloss', mode='min', factor=0.5,
                                             patience=max(PATIENCE // 3, 1), min_lr=1e-6)]
    t0 = time.time()
    hist = model.fit(make_train_ds(Xtr, Ftr, D['ytr'], hp, seed, cw), epochs=MAX_EPOCHS, callbacks=cbs, verbose=VERBOSE)
    prob = predict_subjects(model, Xva, Fva, hp.get('win', 0))
    m = compute_metrics(D['yva'], prob, class_names)
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    m.update(epochs=len(h['loss']), best_epoch=int(np.argmin(h['val_bloss'])) + 1, seconds=time.time() - t0,
             n_params=model.count_params())
    if save_path:
        model.save(save_path)
        joblib.dump({'arch': arch, 'sensor': sensor, 'hp': hp, 'class_names': class_names, **meta},
                    save_path.replace('.keras', '_prep.joblib'))
        np.save(save_path.replace('.keras', '_valprob.npy'), prob)
    return m, prob, h

RESULT_KEYS = ['acc', 'recall', 'specificity', 'precision', 'f1', 'auc', 'pd_sens', 'pd_spec', 'pd_prec', 'pd_f1', 'score',
               'epochs', 'best_epoch', 'seconds', 'n_params']

def worker_main(spec_path):
    """Dijalankan di proses terpisah: python trial8_lib.py --worker spec.json"""
    global RAW, Y, FEAT, OUT_DIR, MAX_EPOCHS, PATIENCE, VERBOSE, BATCH_SIZE
    spec = json.load(open(spec_path))
    OUT_DIR, MAX_EPOCHS, PATIENCE, VERBOSE, BATCH_SIZE = (spec['out_dir'], spec['max_epochs'], spec['patience'],
                                                          spec['verbose'], spec['batch_size'])
    RAW, Y, FEAT = {}, {}, {}
    for s in spec['splits']:
        RAW[s] = np.load(os.path.join(spec['cache_dir'], f'raw_{s}.npy'), mmap_mode='r')
        Y[s] = np.load(os.path.join(spec['cache_dir'], f'y_{s}.npy'))
        FEAT[s] = np.load(os.path.join(OUT_DIR, f'features_{s}_{N_FEAT_PER_CH}.npy'))
    for j in spec['jobs']:
        print(f"\n▶ [{j['group']}|{j['task']}] {MODES.get(j['mode'], j['mode'])} | arsitektur={j['arch']} | "
              f"sensor={SENSORS[j['sensor']]} | seed={j['seed']}", flush=True)
        m, _, h = fit_eval(j['arch'], j['sensor'], j['hp'], j['seed'], save_path=j['path'] or None,
                           data_id=j['data_id'], class_names=j['class_names'])
        json.dump(h, open(j['hist_path'], 'w'))
        json.dump({k: float(m[k]) for k in RESULT_KEYS}, open(j['result_path'], 'w'))
        print(f"  ✓ selesai: recall={m['recall']:.3f}  AUC={m['auc']:.3f}  F1={m['f1']:.3f}  "
              f"epoch terbaik={m['best_epoch']}/{m['epochs']}  ({m['seconds']:.0f} dtk)", flush=True)

if __name__ == '__main__' and sys.argv[1:2] == ['--worker']:
    worker_main(sys.argv[2])
