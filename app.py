"""
Dashboard Tugas Akhir — Klasifikasi Parkinson dari Sinyal Smartwatch (PADS) dengan Hybrid TCN-BiLSTM
Jalankan lokal :  streamlit run app.py
Online         :  deploy repo GitHub ini ke Streamlit Community Cloud (lihat README.md)
"""
import os
import re
import io
import json
import glob

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.signal import welch

import pipeline as P

# =============================================================================
# 0. TEKS YANG BOLEH KAMU UBAH (judul, identitas, temuan utama)
# =============================================================================
JUDUL = 'Klasifikasi Penyakit Parkinson dari Sinyal Smartwatch (PADS) dengan Hybrid TCN-BiLSTM'
SUBJUDUL = 'Dashboard hasil Tugas Akhir · demo prediksi dari file sinyal .bin'
PENULIS = 'Risma Febriyanti · 103052300111'                 # <- ganti
INSTANSI = 'S1 Data Science · Telkom University'          # <- ganti

TEMUAN = [
    'Model usulan (mode A: sinyal + ekstraksi ciri, Hybrid TCN-BiLSTM, ensemble 5 seed) mencapai **accuracy 60,6%**, '
    '**macro recall 58,4%**, dan **ROC-AUC 0,792** pada 71 subjek data test — jauh di atas tebakan acak 3 kelas (33%; AUC 0,5).',
    'Menambahkan ekstraksi ciri ke sinyal mentah (mode A) menaikkan ROC-AUC test dari 0,656 (sinyal saja, mode B) menjadi 0,792. '
    'Mode C (sekuens ciri saja) sedikit lebih tinggi di test (AUC 0,808).',
    'Kelas **Others (DD)** paling sulit dikenali (recall 33%), karena gejala gerak DD mirip Parkinson; Healthy 73% dan Parkinson 69%.',
    'Skor validasi lebih tinggi daripada test (macro recall 0,751 → 0,584): kemampuan generalisasi ke subjek baru '
    'masih terbatas.',
    'Pada tugas biner dengan 5-fold CV seluruh subjek, balanced accuracy **PD vs HC 82,3%** dan **PD vs DD 72,5%**, '
    'sebanding/di atas Varghese et al. (2024) yang hanya memakai smartwatch (79,0% dan 69,2%).',
]

# Angka dari output notebook TRIAL_8 (bagian 11, 14, 16). Dipakai jika folder hasil/tables tidak disertakan.
DATA_INFO = {'Subjek': 469, 'Healthy': 79, "Parkinson's": 276, 'Others (DD)': 114, 'Train': 328, 'Validasi': 70, 'Test': 71}
MODE_TEST = pd.DataFrame({
    'Mode': ['A. Sinyal + ekstraksi ciri (usulan)', 'B. Sinyal saja', 'C. Ekstraksi ciri saja'],
    'Val Recall': [0.751, 0.638, 0.793], 'Val ROC-AUC': [0.865, 0.807, 0.892],
    'Accuracy': [0.606, 0.493, 0.620], 'Recall': [0.584, 0.499, 0.623],
    'Specificity': [0.764, 0.740, 0.785], 'Precision': [0.560, 0.445, 0.579],
    'F1': [0.552, 0.437, 0.588], 'ROC-AUC': [0.792, 0.656, 0.808]}).set_index('Mode')
BINER = pd.DataFrame({
    'Sumber': ['Model 3 kelas (usulan), dibaca biner — test', 'Model biner (usulan), ensemble 5 seed — test',
               'Model biner (usulan), 5-fold CV semua subjek',
               'Varghese 2024 — smartwatch saja', 'Varghese 2024 — smartwatch + kuesioner'],
    'PD vs HC': [0.768, 0.759, 0.823, 0.790, 0.912],
    'PD vs DD': [0.639, 0.679, 0.725, 0.692, 0.724]}).set_index('Sumber')

# Grafik notebook yang memuat LogReg -> tidak ditampilkan di Galeri (gambar PNG tidak bisa diedit).
# Grafik penggantinya (tanpa LogReg) sudah ada di halaman Ringkasan. Hapus nama dari daftar ini jika ingin ditampilkan.
SEMBUNYIKAN = ['figures/test_mode_val_vs_test.png', 'figures/test_confusion_matrix_test.png',
               'figures/test_ci_bootstrap_test.png', 'figures/binary_biner_vs_paper.png']
BUANG_BARIS = 'LogReg'          # baris tabel notebook yang mengandung kata ini tidak ditampilkan

# =============================================================================
# 1. Pengaturan halaman & data pendukung
# =============================================================================
st.set_page_config(page_title='Dashboard TA — Klasifikasi Parkinson', page_icon='🩺', layout='wide')
COLORS = ['#2a9d8f', '#e76f51', '#5a7bd8']           # sama dengan warna kelas di notebook
BASE = os.path.dirname(os.path.abspath(__file__))
HASIL_DIR = os.path.join(BASE, 'hasil')               # isi: figures/ dan tables/ dari TRIAL_8
CONTOH_DIR = os.path.join(BASE, 'contoh_bin')         # isi: file {id}_ml.bin subjek test
WRIST = {'LeftWrist': 'Kiri', 'RightWrist': 'Kanan'}
SENSOR = {'Accelerometer': 'Akselerometer (g)', 'Gyroscope': 'Giroskop (rad/s)'}

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
.hasil-kartu {border-radius: 12px; padding: 18px 22px; color: white; margin-bottom: 8px;}
.hasil-kartu h2 {margin: 0; color: white;} .hasil-kartu p {margin: 0; opacity: .9;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner='Memuat 5 model TCN-BiLSTM (sekali saja, ±10–30 detik)…')
def muat_model():
    cfg, pp, models = P.load_final()
    return cfg, pp, models, P.cek_pipeline(cfg, pp, models)


@st.cache_data
def muat_test_subjects():
    path = os.path.join(P.FINAL_DIR, 'test_subjects.csv')
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=['id', 'file', 'label', 'kelas'])


@st.cache_data
def muat_manifest():
    path = os.path.join(P.FINAL_DIR, 'hasil_manifest.json')
    return json.load(open(path, encoding='utf-8')) if os.path.exists(path) else []


@st.cache_data(show_spinner=False, max_entries=500)
def prediksi_bytes(data: bytes):
    """Cache per isi file: file yang sama tidak dihitung ulang."""
    cfg, pp, models, _ = muat_model()
    x = P.baca_bin(data)
    r = P.predict(x, cfg, pp, models)
    return x, r


def cari_label(nama_file):
    """Label asli jika file adalah subjek test (dicocokkan lewat nama file atau nomor id)."""
    ts = muat_test_subjects()
    if ts.empty:
        return None
    base = os.path.basename(nama_file)
    hit = ts[ts['file'] == base]
    if hit.empty:
        m = re.search(r'(\d+)', base)
        if m:
            hit = ts[ts['id'].astype(int) == int(m.group(1))]
    return None if hit.empty else int(hit['label'].iloc[0])


def path_hasil(rel):
    """'figures/x.png' -> hasil/figures/x.png, atau hasil_figures/x.png (dua susunan folder sama-sama diterima)."""
    p = os.path.join(HASIL_DIR, rel)
    return p if os.path.exists(p) else os.path.join(BASE, 'hasil_' + rel)


def pct(v):
    return f'{v * 100:.1f}%'


def fig_style(fig, h=320, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), template='plotly_white',
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1), **kw)
    return fig


def bar_prob(prob, title='Probabilitas kelas'):
    fig = go.Figure(go.Bar(x=[float(p) for p in prob], y=P.CLASS_NAMES, orientation='h', marker_color=COLORS,
                           text=[pct(p) for p in prob], textposition='auto'))
    fig.update_xaxes(range=[0, 1], tickformat='.0%')
    fig.update_yaxes(autorange='reversed')
    return fig_style(fig, 240, title=title)


def confusion_fig(cm, labels, title):
    cmp = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    txt = [[f'{cm[i, j]}<br>({cmp[i, j] * 100:.0f}%)' for j in range(len(labels))] for i in range(len(labels))]
    fig = go.Figure(go.Heatmap(z=cmp, x=labels, y=labels, text=txt, texttemplate='%{text}', colorscale='Blues',
                               zmin=0, zmax=1, showscale=False))
    fig.update_xaxes(title='Prediksi'); fig.update_yaxes(title='Aktual', autorange='reversed')
    return fig_style(fig, 360, title=title)


# =============================================================================
# 2. Halaman: Ringkasan penelitian
# =============================================================================
def halaman_ringkasan():
    st.title(JUDUL)
    st.caption(f'{SUBJUDUL} · {PENULIS} · {INSTANSI}')

    cfg = None
    if os.path.exists(os.path.join(P.FINAL_DIR, 'model_final.json')):
        cfg = json.load(open(os.path.join(P.FINAL_DIR, 'model_final.json'), encoding='utf-8'))
    mt = cfg['metrik_test_ensemble'] if cfg else MODE_TEST.iloc[0].to_dict()
    mv = cfg['metrik_validasi_ensemble'] if cfg else {}

    st.subheader('Hasil model usulan pada data test')
    cols = st.columns(6)
    for c, k in zip(cols, ['Accuracy', 'Recall', 'Specificity', 'Precision', 'F1', 'ROC-AUC']):
        v = mt[k]; d = (v - mv[k]) if k in mv else None
        c.metric(f'{k} (macro)' if k not in ('Accuracy', 'ROC-AUC') else k, f'{v:.3f}',
                 delta=None if d is None else f'{d:+.3f} vs validasi', border=True,
                 help='Ensemble 5 seed, 71 subjek test. Delta = selisih terhadap skor validasi.')

    st.markdown('#### Temuan utama')
    for t in TEMUAN:
        st.markdown(f'- {t}')

    st.divider()
    a, b = st.columns([1, 1.4])
    with a:
        st.markdown('#### Data: PADS (PhysioNet)')
        fig = go.Figure(go.Pie(labels=P.CLASS_NAMES, values=[DATA_INFO[k] for k in P.CLASS_NAMES], hole=.55,
                               marker_colors=COLORS, textinfo='label+value'))
        fig_style(fig, 300, showlegend=False,
                  annotations=[dict(text=f"{DATA_INFO['Subjek']}<br>subjek", showarrow=False, font_size=16)])
        st.plotly_chart(fig, width='stretch')
        st.markdown(f"Split per subjek 70/15/15: **{DATA_INFO['Train']} train · {DATA_INFO['Validasi']} validasi · "
                    f"{DATA_INFO['Test']} test**. Setiap subjek = 11 tugas gerak × 2 pergelangan × "
                    "2 sensor × 3 sumbu = **132 kanal**, 976 sampel (100 Hz, 9,76 detik).")
    with b:
        st.markdown('#### Validasi vs test (model usulan)')
        if mv:
            ks = list(mt)
            fig = go.Figure([go.Bar(name='Validasi', x=ks, y=[mv[k] for k in ks], marker_color='#b8c7e0',
                                    text=[f'{mv[k]:.2f}' for k in ks], textposition='outside'),
                             go.Bar(name='Test', x=ks, y=[mt[k] for k in ks], marker_color='#2a6fdb',
                                    text=[f'{mt[k]:.2f}' for k in ks], textposition='outside')])
            fig.update_yaxes(range=[0, 1.05])
            st.plotly_chart(fig_style(fig, 330, barmode='group'), width='stretch')
        if cfg and 'test_per_kelas' in cfg:
            pk = pd.DataFrame(cfg['test_per_kelas']).set_index('Kelas')
            st.dataframe(pk.style.format({c: '{:.3f}' for c in pk.columns if c != 'n'}), width='stretch')

    st.divider()
    st.markdown('#### Perbandingan mode input (sensor gabungan, ensemble, data test)')
    metr = st.segmented_control('Metrik', ['Accuracy', 'Recall', 'Specificity', 'Precision', 'F1', 'ROC-AUC'],
                                default='ROC-AUC', key='metrik_mode')
    metr = metr or 'ROC-AUC'
    d = MODE_TEST[metr]
    fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation='h', text=[f'{v:.3f}' for v in d.values],
                           marker_color=['#2a6fdb', '#e07b39', '#3a9e6f']))
    fig.update_yaxes(autorange='reversed'); fig.update_xaxes(range=[0, 1])
    st.plotly_chart(fig_style(fig, 250, title=f'Test {metr}'), width='stretch')
    with st.expander('Tabel lengkap'):
        st.dataframe(MODE_TEST.style.format('{:.3f}'), width='stretch')

    st.markdown('#### Klasifikasi biner vs paper Varghese et al. (2024) — balanced accuracy')
    tugas = st.radio('Tugas', ['PD vs HC', 'PD vs DD'], horizontal=True, key='tugas_biner')
    d = BINER[tugas]
    warna = ['#e07b39', '#2a6fdb', '#1f4e9c', '#c9ccd3', '#c9ccd3']
    fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation='h', marker_color=warna, text=[pct(v) for v in d.values]))
    fig.update_yaxes(autorange='reversed'); fig.update_xaxes(range=[0.4, 1], tickformat='.0%')
    st.plotly_chart(fig_style(fig, 320), width='stretch')
    st.caption('Paper memakai nested 5-fold CV pada semua subjek; baris "test" memakai hold-out test yang sama dengan model 3 kelas.')


# =============================================================================
# 3. Halaman: Demo prediksi file .bin
# =============================================================================
def grafik_sinyal(x, kunci):
    a, b, c = st.columns(3)
    task = a.selectbox('Tugas', P.TASKS, key=f'task_{kunci}')
    wrist = b.selectbox('Pergelangan', list(WRIST), format_func=WRIST.get, key=f'wr_{kunci}')
    sensor = c.selectbox('Sensor', list(SENSOR), format_func=SENSOR.get, key=f'sn_{kunci}')
    t = np.arange(P.N_TIMESTEPS) / P.FS
    fig = go.Figure()
    for ax_, col in zip('XYZ', ['#2a6fdb', '#e07b39', '#3a9e6f']):
        ch = P.CHANNELS.index(f'{task}_{wrist}_{sensor}_{ax_}')
        fig.add_trace(go.Scatter(x=t, y=x[:, ch], name=ax_, mode='lines', line=dict(width=1, color=col)))
    cfg = muat_model()[0]
    for s in cfg['window_starts']:
        fig.add_vrect(x0=s / P.FS, x1=(s + cfg['win']) / P.FS, fillcolor='gray', opacity=0.04, line_width=0)
    fig.update_xaxes(title='Waktu (detik)'); fig.update_yaxes(title=SENSOR[sensor])
    st.plotly_chart(fig_style(fig, 330, title=f'{task} · {WRIST[wrist]} · {SENSOR[sensor]}'), width='stretch',
                    key=f's_{kunci}')
    st.caption('Area abu-abu tipis = 5 window (512 sampel) yang dibaca model; prediksinya dirata-rata.')


def tampil_detail(nama, x, r, label):
    prob = r['prob']; k = int(np.argmax(prob))
    warna = COLORS[k]
    benar = '' if label is None else (' · ✅ sesuai label asli' if label == k else f' · ❌ label asli: {P.CLASS_NAMES[label]}')
    st.markdown(f"""<div class="hasil-kartu" style="background:{warna}">
        <p>{nama}</p><h2>{P.CLASS_NAMES[k]} — {pct(prob[k])}</h2>
        <p>Prediksi ensemble 5 model × {len(r['per_window'])} window{benar}</p></div>""", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(bar_prob(prob, 'Probabilitas akhir'), width='stretch', key=f'p_{nama}')
    with c2:
        cfg = muat_model()[0]
        seeds = [f'seed {s}' for s in cfg['seeds']]
        fig = go.Figure([go.Bar(name=P.CLASS_NAMES[i], x=seeds, y=r['per_model'][:, i], marker_color=COLORS[i])
                         for i in range(3)])
        fig.update_yaxes(range=[0, 1], tickformat='.0%')
        st.plotly_chart(fig_style(fig, 240, barmode='stack', title='Per model (seed)'), width='stretch', key=f'm_{nama}')

    t1, t2, t3 = st.tabs(['📈 Sinyal', '🌊 Spektrum frekuensi', '🪟 Per window'])
    with t1:
        grafik_sinyal(x, nama)
    with t2:
        task2 = st.selectbox('Tugas', P.TASKS, key=f'task2_{nama}')
        f, Pw = welch(x.T, fs=P.FS, nperseg=100, axis=-1)
        fig = go.Figure()
        for wrist_ in WRIST:
            chs = [P.CHANNELS.index(f'{task2}_{wrist_}_Gyroscope_{a_}') for a_ in 'XYZ']
            fig.add_trace(go.Scatter(x=f, y=np.log10(Pw[chs].mean(0) + 1e-12), name=f'Giroskop {WRIST[wrist_]}',
                                     mode='lines+markers'))
        fig.add_vrect(x0=4, x1=6, fillcolor='#e76f51', opacity=0.12, line_width=0, annotation_text='4–6 Hz tremor istirahat')
        fig.add_vrect(x0=8, x1=12, fillcolor='#5a7bd8', opacity=0.10, line_width=0, annotation_text='8–12 Hz')
        fig.update_xaxes(range=[0, 20], title='Frekuensi (Hz)'); fig.update_yaxes(title='log10 daya')
        st.plotly_chart(fig_style(fig, 330, title=f'PSD Welch — {task2}'), width='stretch', key=f'f_{nama}')
        band = (f >= 4) & (f <= 6)
        tp = [np.log10(Pw[[i for i, n in enumerate(P.CHANNELS) if n.startswith(tk + '_') and 'Gyro' in n]][:, band]
                       .sum(-1).mean() + 1e-12) for tk in P.TASKS]
        fig = go.Figure(go.Bar(x=P.TASKS, y=tp, marker_color='#e76f51'))
        fig.update_yaxes(title='log10 daya 4–6 Hz')
        st.plotly_chart(fig_style(fig, 260, title='Daya pita tremor 4–6 Hz per tugas (giroskop)'), width='stretch',
                        key=f'tp_{nama}')
    with t3:
        cfg = muat_model()[0]
        lbl = [f"{s / P.FS:.2f}–{(s + cfg['win']) / P.FS:.2f} dtk" for s in cfg['window_starts']]
        fig = go.Figure(go.Heatmap(z=r['per_window'], x=P.CLASS_NAMES, y=lbl, colorscale='YlGnBu', zmin=0, zmax=1,
                                   text=[[pct(v) for v in row] for row in r['per_window']], texttemplate='%{text}'))
        fig.update_yaxes(autorange='reversed', title='Window')
        st.plotly_chart(fig_style(fig, 300, title='Probabilitas per window (rata-rata 5 model)'), width='stretch',
                        key=f'w_{nama}')


def ringkasan_batch(hasil):
    rows = []
    for nama, x, r, label in hasil:
        k = int(np.argmax(r['prob']))
        rows.append({'File': nama, 'Prediksi': P.CLASS_NAMES[k], 'Keyakinan': float(r['prob'][k]),
                     **{f'P({c})': float(p) for c, p in zip(P.CLASS_NAMES, r['prob'])},
                     'Label asli': '-' if label is None else P.CLASS_NAMES[label],
                     'Benar?': '-' if label is None else ('✅' if label == k else '❌')})
    df = pd.DataFrame(rows)
    st.dataframe(df, width='stretch', hide_index=True, column_config={
        'Keyakinan': st.column_config.ProgressColumn('Keyakinan', format='percent', min_value=0, max_value=1),
        **{f'P({c})': st.column_config.NumberColumn(format='%.3f') for c in P.CLASS_NAMES}})
    st.download_button('⬇️ Unduh hasil (CSV)', df.to_csv(index=False).encode(), 'hasil_prediksi.csv', 'text/csv')

    lab = [h for h in hasil if h[3] is not None]
    if len(lab) >= 2:
        y = np.array([h[3] for h in lab]); Pm = np.stack([h[2]['prob'] for h in lab])
        m = P.compute_metrics(y, Pm)
        st.markdown(f'#### Evaluasi {len(lab)} file yang labelnya diketahui')
        cs = st.columns(6)
        for c, k in zip(cs, ['Accuracy', 'Recall', 'Specificity', 'Precision', 'F1', 'ROC-AUC']):
            c.metric(k, '-' if np.isnan(m[k]) else f'{m[k]:.3f}', border=True)
        st.plotly_chart(confusion_fig(m['cm'], P.CLASS_NAMES, 'Confusion matrix'), width='stretch')

        # Uji konsistensi: jika semua subjek test dimasukkan, hasilnya harus sama dengan notebook bagian 16/17
        ts = muat_test_subjects(); cfg = muat_model()[0]
        if len(lab) == len(ts) and len(ts) > 0:
            ref = cfg['metrik_test_ensemble']
            selisih = {k: abs(m[k] - ref[k]) for k in ref}
            if max(selisih.values()) < 1e-3:
                st.success('✅ **Pipeline terverifikasi.** Semua subjek test diproses dan metriknya sama dengan '
                           f'hasil notebook TRIAL_8 (selisih maksimum {max(selisih.values()):.1e}).')
            else:
                st.error('Metrik berbeda dengan notebook: ' + ', '.join(f'{k} {m[k]:.4f} vs {ref[k]:.4f}' for k in ref))


def halaman_demo():
    st.title('🔬 Demo prediksi dari file sinyal .bin')
    st.markdown('Masukkan file **`{id}_ml.bin`** dari folder `movement/` dataset PADS (float32, 132 kanal × 976 sampel = '
                f'{P.BIN_BYTES:,} byte). Dashboard menjalankan pipeline yang sama dengan notebook: ekstraksi 4.620 ciri → '
                'standarisasi & seleksi 2.048 ciri → Z-score sinyal → 5 window × 5 model → rata-rata probabilitas.')
    st.warning('Demo penelitian, **bukan alat diagnosis medis**.', icon='⚠️')

    try:
        cfg, pp, models, cek = muat_model()
    except Exception as e:
        st.error(f'Folder `model_final/` belum lengkap atau gagal dimuat: {e}')
        st.stop()

    contoh = sorted(glob.glob(os.path.join(CONTOH_DIR, '*.bin')))
    sumber = st.segmented_control('Sumber data', ['Upload file .bin', 'Contoh data test'],
                                  default='Upload file .bin', key='sumber')
    files = []                                        # list (nama, bytes)
    if sumber == 'Contoh data test':
        if not contoh:
            st.info('Folder `contoh_bin/` kosong. Salin file .bin subjek test ke folder itu (lihat README).')
        else:
            ts = muat_test_subjects().set_index('file')
            def fmt(p):
                b = os.path.basename(p)
                return f"{b}  ({ts.loc[b, 'kelas']})" if tampil_label and b in ts.index else b
            if 'pilih_test' not in st.session_state:
                st.session_state['pilih_test'] = contoh[:1]

            def pilih_semua():
                st.session_state['pilih_test'] = contoh

            c1, c2 = st.columns([3, 1])
            tampil_label = c2.toggle('Tampilkan label', value=False)
            c2.button('Pilih semua (uji konsistensi)', on_click=pilih_semua)
            pilih = c1.multiselect(f'Pilih subjek test ({len(contoh)} tersedia)', contoh, key='pilih_test',
                                   format_func=fmt)
            files = [(os.path.basename(p), open(p, 'rb').read()) for p in pilih]
    else:
        up = st.file_uploader('Unggah satu atau beberapa file .bin', type=['bin'], accept_multiple_files=True)
        files = [(u.name, u.getvalue()) for u in (up or [])]
        if not files:
            st.stop()

        # Tahap A — membaca & memvalidasi berkas. Model BELUM dijalankan.
        terbaca = []
        for nama, data in files:
            try:
                x = P.baca_bin(data)
            except P.BinError as e:
                st.error(f'**{nama}** ditolak: {e} Model tidak dijalankan untuk berkas ini.')
                continue
            lab = cari_label(nama)
            st.success(f'**{nama}** terbaca sebagai matriks **{x.shape[0]} × {x.shape[1]}** '
                       f'({x.shape[0]} sampel × {x.shape[1]} kanal, float32)'
                       + ('' if lab is None else f' · label asli (test_subjects.csv): **{P.CLASS_NAMES[lab]}**'))
            terbaca.append((nama, data, x))
        if not terbaca:
            st.stop()
        if len(terbaca) == 1:
            st.markdown('##### Sinyal berkas')
            grafik_sinyal(terbaca[0][2], 'pra_' + terbaca[0][0])

        # Tahap B — prediksi dijalankan setelah tombol ditekan
        kunci = tuple(P.file_hash(d) for _, d, _ in terbaca)
        if st.session_state.get('sudah_prediksi') != kunci:
            if not st.button('▶️ Jalankan prediksi', type='primary'):
                st.stop()
            st.session_state['sudah_prediksi'] = kunci
        st.divider()
        files = [(nama, data) for nama, data, _ in terbaca]

    if not files:
        st.stop()

    hasil, gagal = [], []
    bar = st.progress(0.0, text='Memproses…') if len(files) > 1 else None
    for i, (nama, data) in enumerate(files):
        try:
            x, r = prediksi_bytes(data)
            hasil.append((nama, x, r, cari_label(nama)))
        except P.BinError as e:
            gagal.append((nama, str(e)))
        if bar:
            bar.progress((i + 1) / len(files), text=f'Memproses {i + 1}/{len(files)}: {nama}')
    if bar:
        bar.empty()
    for nama, e in gagal:
        st.error(f'**{nama}** ditolak: {e}')
    if not hasil:
        st.stop()

    if len(hasil) == 1:
        tampil_detail(*hasil[0])
    else:
        st.subheader(f'Hasil {len(hasil)} file')
        ringkasan_batch(hasil)
        st.divider()
        pilih = st.selectbox('Lihat detail file', [h[0] for h in hasil])
        tampil_detail(*next(h for h in hasil if h[0] == pilih))


# =============================================================================
# 4. Halaman: Spesifikasi model & pipeline
# =============================================================================
def halaman_spesifikasi():
    st.title('⚙️ Spesifikasi model & pipeline')
    try:
        cfg, pp, models, cek = muat_model()
    except Exception as e:
        st.error(f'Folder `model_final/` gagal dimuat: {e}')
        st.stop()

    st.markdown(f"**{cfg['nama']}** · dibuat {cfg.get('dibuat', '-')}")
    c = st.columns(4)
    c[0].metric('Jumlah model (seed)', len(models), border=True)
    c[1].metric('Input sinyal', f"{cfg['model_inputs']['sig'][0]} × {cfg['model_inputs']['sig'][1]}", border=True)
    c[2].metric('Input ciri global', cfg['model_inputs']['feat'][0], border=True)
    c[3].metric('Parameter per model', f'{models[0].count_params():,}'.replace(',', '.'), border=True)

    st.markdown('#### Cek kecocokan pipeline (otomatis saat dashboard dibuka)')
    df = pd.DataFrame(cek, columns=['Cek', 'Lulus', 'Keterangan'])
    df['Lulus'] = df['Lulus'].map({True: '✅', False: '❌'})
    if (df['Lulus'] == '✅').all():
        st.success(f'Semua {len(df)} cek lulus: file .bin yang diunggah diproses persis seperti di notebook.')
    else:
        st.error('Ada cek yang gagal — periksa isi folder model_final/.')
    st.dataframe(df, width='stretch', hide_index=True)
    st.caption('Verifikasi akhir: buka halaman Demo → "Contoh data test" → "Pilih semua". Jika seluruh subjek test dimasukkan, '
               'dashboard membandingkan metriknya dengan hasil notebook.')

    a, b = st.columns(2)
    with a:
        st.markdown('#### Urutan pipeline')
        for s in cfg['pipeline']:
            st.markdown(f'- {s}')
        st.markdown('#### Arsitektur Hybrid TCN-BiLSTM')
        hp = cfg['hp']
        st.markdown(f"""
- **Jalur sinyal** `({hp['win']}, 132)` → blok residual TCN (2 × Conv1D causal, {hp['tcn_filters']} filter, kernel {hp['kernel_size']},
  dilation {hp['dilation']} & {hp['dilation'] * 2}, BatchNorm, LeakyReLU, SpatialDropout, shortcut 1×1) → MaxPooling {hp['pool']}
  → 2 × BiLSTM ({hp['lstm_units']} unit) → GlobalAveragePooling
- **Cabang ciri global** `({cfg['model_inputs']['feat'][0]},)` → Dropout → Dense(64) → Dropout
- **Gabung** → Dense(32, ReLU) → Dense(3, Softmax)
- Ensemble: rata-rata probabilitas {len(models)} seed × {len(cfg['window_starts'])} window""")
    with b:
        st.markdown('#### Hyperparameter terpilih (Random Search)')
        st.dataframe(pd.Series(cfg['hp'], name='Nilai').astype(str).to_frame(), width='stretch')
        st.markdown('#### Versi library saat training')
        st.dataframe(pd.Series(cfg['versions'], name='Versi').to_frame(), width='stretch')
    with st.expander('Daftar 132 kanal (urutan input)'):
        st.dataframe(pd.DataFrame({'Indeks': range(len(P.CHANNELS)), 'Kanal': P.CHANNELS}), hide_index=True, width='stretch')
    with st.expander('Ringkasan layer model (seed pertama)'):
        buf = io.StringIO(); models[0].summary(print_fn=lambda s, **k: buf.write(s + '\n'), line_length=110)
        st.code(buf.getvalue())


# =============================================================================
# 5. Halaman: Galeri grafik & tabel dari notebook
# =============================================================================
def halaman_galeri():
    st.title('🖼️ Galeri hasil notebook TRIAL_8')
    man = muat_manifest()
    if not man:
        st.info('`model_final/hasil_manifest.json` tidak ditemukan.')
        st.stop()
    bagian = list(dict.fromkeys(it['section_title'] for it in man))
    c1, c2, c3 = st.columns([2, 1, 2])
    pilih = c1.selectbox('Bagian', ['Semua'] + bagian)
    jenis = c2.segmented_control('Jenis', ['Grafik', 'Tabel'], selection_mode='multi', default=['Grafik', 'Tabel'])
    cari = c3.text_input('Cari judul', '')
    items = [it for it in man if it['file'] not in SEMBUNYIKAN and (pilih == 'Semua' or it['section_title'] == pilih)
             and ({'fig': 'Grafik', 'table': 'Tabel'}[it['type']] in (jenis or []))
             and cari.lower() in it['title'].lower()]
    st.caption(f'{len(items)} item')
    for sec in dict.fromkeys(it['section_title'] for it in items):
        st.subheader(sec)
        for it in [i for i in items if i['section_title'] == sec]:
            path = path_hasil(it['file'])
            st.markdown(f"**{it['title']}**")
            if not os.path.exists(path):
                st.caption(f'⚠️ File `hasil_{it["file"]}` belum ada di repo.')
                continue
            if it['type'] == 'fig':
                st.image(path, width='stretch')
            else:
                df = pd.read_csv(path)
                buang = df.astype(str).apply(lambda r: r.str.contains(BUANG_BARIS, case=False)).any(axis=1)
                df = df[~buang]
                df = df.set_index(df.columns[0])
                st.dataframe(df, width='stretch')
                st.download_button('⬇️ CSV', df.to_csv().encode(), os.path.basename(path), 'text/csv',
                                   key=f'dl_{it["file"]}')
            if it.get('caption'):
                st.caption(it['caption'])


# =============================================================================
# 6. Navigasi
# =============================================================================
with st.sidebar:
    st.markdown('### 🩺 Dashboard TA')
    st.caption(JUDUL)
    halaman = st.radio('Halaman', ['📊 Ringkasan penelitian', '🔬 Demo prediksi .bin', '⚙️ Spesifikasi & pipeline',
                                   '🖼️ Galeri hasil'], label_visibility='collapsed')
    st.divider()
    ok = os.path.exists(os.path.join(P.FINAL_DIR, 'model_final.json'))
    st.caption(('✅ Folder model_final ditemukan' if ok else '❌ Folder model_final belum ada') +
               f" · {len(glob.glob(os.path.join(CONTOH_DIR, '*.bin')))} contoh .bin")
    st.caption('Model: Hybrid TCN-BiLSTM, mode A (sinyal + ekstraksi ciri), sensor gabungan, ensemble 5 seed.')
    if ok:
        try:
            _cfg, _pp, _models, _cek = muat_model()
            st.success(f"✅ {len(_models)} model ensemble + preprocess.npz dimuat · "
                       f"{sum(c[1] for c in _cek)}/{len(_cek)} cek pipeline lulus")
        except Exception as e:
            st.error(f'Model gagal dimuat: {e}')

{'📊 Ringkasan penelitian': halaman_ringkasan, '🔬 Demo prediksi .bin': halaman_demo,
 '⚙️ Spesifikasi & pipeline': halaman_spesifikasi, '🖼️ Galeri hasil': halaman_galeri}[halaman]()
