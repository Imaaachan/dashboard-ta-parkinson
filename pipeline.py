"""
pipeline.py — pipeline inferensi model final TRIAL_8 untuk dashboard.

Isinya SAMA PERSIS dengan pipeline di notebook TRIAL_8:
  * extract_features()  : disalin apa adanya dari sel bagian 5 notebook (trial8_lib.py)
  * window_starts()     : disalin apa adanya dari sel bagian 7 notebook
  * predict()           : langkah yang sama dengan predict_from_final() di bagian 17.1

Tambahan khusus dashboard (tidak mengubah hasil):
  * baca_bin()          : membaca file .bin dari upload (bytes), bukan dari path, + validasi ukuran/NaN
  * cek_pipeline()      : uji kecocokan folder model_final/ (bentuk input model, preprocess, window)
  * detail per model (seed) dan per window, untuk ditampilkan di dashboard
"""
import os
import json
import hashlib

import numpy as np
from scipy.signal import welch

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

# ---------------------------------------------------------------------------
# Spesifikasi data (sama dengan notebook)
# ---------------------------------------------------------------------------
FS, N_TIMESTEPS, N_CHANNELS = 100, 976, 132
CLASS_NAMES = ['Healthy', "Parkinson's", 'Others (DD)']
TASKS = ['Relaxed1', 'Relaxed2', 'RelaxedTask1', 'RelaxedTask2', 'StretchHold', 'HoldWeight',
         'DrinkGlas', 'CrossArms', 'TouchNose', 'Entrainment1', 'Entrainment2']
CHANNELS = [f'{t}_{w}_{s}_{a}' for t in TASKS for w in ['LeftWrist', 'RightWrist']
            for s in ['Accelerometer', 'Gyroscope'] for a in 'XYZ']
BIN_BYTES = N_CHANNELS * N_TIMESTEPS * 4          # float32 -> 515.328 byte per subjek

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_DIR = os.path.join(BASE_DIR, 'model_final')


# ---------------------------------------------------------------------------
# Disalin dari notebook (bagian 5) — JANGAN diubah agar hasil identik
# ---------------------------------------------------------------------------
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


N_FEAT_PER_CH = 35


# ---------------------------------------------------------------------------
# Disalin dari notebook (bagian 7) — JANGAN diubah
# ---------------------------------------------------------------------------
def eff_win(win, T):
    return T if (not win or win >= T) else int(win)


def window_starts(win, T=N_TIMESTEPS):
    win = eff_win(win, T)
    if win >= T:
        return [0]
    s = list(range(0, T - win + 1, max(1, win // 4) if T < N_TIMESTEPS else max(32, win // 4)))
    if s[-1] != T - win:
        s.append(T - win)
    return s


# ---------------------------------------------------------------------------
# Membaca file .bin (tambahan dashboard)
# ---------------------------------------------------------------------------
class BinError(ValueError):
    pass


def baca_bin(data):
    """bytes isi file {id}_ml.bin -> array (976, 132) float32, sama dengan load_subject() di notebook.

    Notebook: np.fromfile(path, float32).reshape(132, 976).T
    """
    if isinstance(data, (str, os.PathLike)):
        with open(data, 'rb') as f:
            data = f.read()
    n = len(data)
    if n != BIN_BYTES:
        raise BinError(f'Ukuran file {n:,} byte, seharusnya {BIN_BYTES:,} byte '
                       f'(132 kanal × 976 sampel × float32). Pastikan ini file "{{id}}_ml.bin" dari folder movement/ PADS.')
    raw = np.frombuffer(data, dtype='<f4')
    if not np.all(np.isfinite(raw)):
        raise BinError(f'File berisi {int((~np.isfinite(raw)).sum())} nilai NaN/Inf. Data PADS asli tidak memiliki NaN; '
                       'file kemungkinan rusak.')
    return raw.reshape(N_CHANNELS, N_TIMESTEPS).T.astype(np.float32).copy()


def file_hash(data):
    return hashlib.md5(data).hexdigest()


# ---------------------------------------------------------------------------
# Memuat model final
# ---------------------------------------------------------------------------
def load_final(final_dir=FINAL_DIR):
    """Membaca model_final.json, preprocess.npz, dan semua model .keras (compile=False, seperti notebook)."""
    import keras
    cfg = json.load(open(os.path.join(final_dir, 'model_final.json'), encoding='utf-8'))
    pp = dict(np.load(os.path.join(final_dir, 'preprocess.npz')))
    models = [keras.models.load_model(os.path.join(final_dir, f), compile=False) for f in cfg['model_files']]
    return cfg, pp, models


def preprocess(x_raw, cfg, pp):
    """Langkah 2-5 pipeline: ciri global terpilih (1, 2048) dan window sinyal ternormalisasi (n_window, win, 132)."""
    F3 = extract_features(x_raw[None])                                     # (1, 132, 35)
    z = (F3.reshape(1, -1) - pp['scaler_mean']) / pp['scaler_scale']
    z = np.nan_to_num(np.clip(z, -6, 6))[:, pp['feat_idx']].astype(np.float32)
    xn = ((x_raw - pp['mu']) / pp['sd']).astype(np.float32)
    sig = np.stack([xn[s:s + cfg['win']] for s in cfg['window_starts']])
    return z, sig, F3[0]


def predict(x_raw, cfg, pp, models):
    """Sama dengan predict_from_final() di notebook, ditambah detail per model dan per window.

    Return dict:
      prob        : (3,)  probabilitas akhir (rata-rata semua window dan semua model)
      per_model   : (n_model, 3)   rata-rata antar window untuk tiap model (seed)
      per_window  : (n_window, 3)  rata-rata antar model untuk tiap window
      features    : (132, 35) ciri global mentah (sebelum standarisasi)
    """
    z, sig, F3 = preprocess(x_raw, cfg, pp)
    feat = np.repeat(z, len(sig), axis=0)
    P = np.stack([m({'sig': sig, 'feat': feat}, training=False).numpy() for m in models])   # (n_model, n_window, 3)
    return {'prob': P.mean(axis=(0, 1)), 'per_model': P.mean(1), 'per_window': P.mean(0), 'features': F3}


# ---------------------------------------------------------------------------
# Uji kecocokan folder model_final/ dengan pipeline
# ---------------------------------------------------------------------------
def cek_pipeline(cfg, pp, models):
    """Daftar (nama cek, lulus?, keterangan). Dipakai di halaman Spesifikasi dashboard."""
    hasil = []

    def add(nama, ok, ket):
        hasil.append((nama, bool(ok), ket))

    win = int(cfg['win'])
    n_feat = int(cfg['model_inputs']['feat'][0])
    add('Spesifikasi data', cfg['n_timesteps'] == N_TIMESTEPS and cfg['n_channels'] == N_CHANNELS and cfg['fs'] == FS,
        f"{cfg['n_channels']} kanal × {cfg['n_timesteps']} sampel, {cfg['fs']} Hz")
    add('Urutan kanal sama dengan notebook', cfg.get('channels', CHANNELS) == CHANNELS, '132 nama kanal dicocokkan satu per satu')
    add('Nama kelas', cfg['class_names'] == CLASS_NAMES, ', '.join(cfg['class_names']))
    add('Statistik Z-score global (mu, sd)', pp['mu'].shape == (N_CHANNELS,) and pp['sd'].shape == (N_CHANNELS,)
        and np.all(pp['sd'] > 0), f"mu {pp['mu'].shape}, sd {pp['sd'].shape}")
    add('Scaler ciri global', pp['scaler_mean'].shape == (N_CHANNELS * N_FEAT_PER_CH,)
        and pp['scaler_scale'].shape == (N_CHANNELS * N_FEAT_PER_CH,),
        f"{pp['scaler_mean'].shape[0]} ciri (132 × 35)")
    add('Indeks ciri terpilih (ANOVA)', len(pp['feat_idx']) == n_feat and pp['feat_idx'].max() < N_CHANNELS * N_FEAT_PER_CH,
        f"{len(pp['feat_idx'])} ciri dipilih, model meminta {n_feat}")
    add('Posisi window', window_starts(win) == list(cfg['window_starts']),
        f"win = {win} sampel, mulai di {cfg['window_starts']}")
    for f, m in zip(cfg['model_files'], models):
        ins = [tuple(t.shape) for t in m.inputs]
        sig_ok = any(s[1:] == (win, N_CHANNELS) for s in ins)
        feat_ok = any(s[1:] == (n_feat,) for s in ins)
        out_ok = tuple(m.outputs[0].shape)[-1] == len(CLASS_NAMES)
        add(f'Model {f}', sig_ok and feat_ok and out_ok,
            f"input {ins}, output {tuple(m.outputs[0].shape)}")
    # uji jalan pipeline pada sinyal sintetis (memastikan semua langkah bisa dieksekusi)
    try:
        rng = np.random.default_rng(0)
        x = (rng.standard_normal((N_TIMESTEPS, N_CHANNELS)) * pp['sd'] + pp['mu']).astype(np.float32)
        r = predict(x, cfg, pp, models)
        add('Uji jalan pipeline (sinyal sintetis)', np.isclose(r['prob'].sum(), 1, atol=1e-4),
            f"probabilitas = {[round(float(v), 3) for v in r['prob']]} (jumlah {r['prob'].sum():.4f})")
    except Exception as e:  # pragma: no cover
        add('Uji jalan pipeline (sinyal sintetis)', False, repr(e))
    return hasil


# ---------------------------------------------------------------------------
# Metrik (disalin dari compute_metrics notebook, tanpa pandas/sklearn kecuali AUC)
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_prob):
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true)
    K = y_prob.shape[1]
    y_pred = np.argmax(y_prob, axis=1)
    cm = np.zeros((K, K), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    total = cm.sum(); rec, spec, prec, f1 = [], [], [], []
    for i in range(K):
        TP = cm[i, i]; FN = cm[i].sum() - TP; FP = cm[:, i].sum() - TP; TN = total - TP - FN - FP
        r = TP / (TP + FN) if TP + FN else 0.0
        s = TN / (TN + FP) if TN + FP else 0.0
        p_ = TP / (TP + FP) if TP + FP else 0.0
        rec.append(r); spec.append(s); prec.append(p_); f1.append(2 * p_ * r / (p_ + r) if p_ + r else 0.0)
    try:
        auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro', labels=list(range(K)))
    except ValueError:                      # mis. hanya satu kelas di data yang diunggah
        auc = float('nan')
    return {'Accuracy': np.trace(cm) / total, 'Recall': np.mean(rec), 'Specificity': np.mean(spec),
            'Precision': np.mean(prec), 'F1': np.mean(f1), 'ROC-AUC': auc,
            'cm': cm, 'per_class': {'Recall': rec, 'Specificity': spec, 'Precision': prec, 'F1': f1}}
