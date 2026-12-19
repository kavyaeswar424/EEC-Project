r"""
gamma_analysis.py — stimulus-free (broadband) and slow gamma, every session:
the gamma-analysis pipeline of Biswas, Aggarwal, Sharma & Ray (2026), Imaging
Neuroscience 4, doi:10.1162/IMAG.a.1145 (Sections 2.6-2.8; artefact rules
from Murty & Ray 2022), ADAPTED to this experiment (rest, n-back, meditation,
EPROJ; 32 channels; no eye tracker; one participant). How it was adapted is
listed below and in every report.

    python gamma_analysis.py sub-PAC003                       every analysed session
    python gamma_analysis.py sub-PAC003 --ses ses-01 ses-03   chosen sessions

NOTHING ALREADY DONE IS REDONE. Input = each session's preprocessed checkpoint
(preprocessed_raw.fif: notch, 0.5-100 Hz, bad channels, average reference,
ICA), i.e. the same cleaned data as every other analysis. Markers are re-read
from the recording with the v2 clock alignment (FileLoading.xdf_annotations),
because the checkpoint still holds the v1 marker times.

Two stages
  1. per recording, ONCE: trial spectra + artefact rejection ->
       RESULTS_DIR/<sub>/<ses>/gamma/trials_<main|eproj>.npz, qc.tsv, log.txt
     Skipped when it exists (add --redo-trials to rebuild on purpose).
  2. statistics + figures for the chosen sessions (rows = sessions) ->
       RESULTS_DIR/<sub>/analyses/07_gamma_broadband_and_slow_gamma/<sub>_<ses>_<date>/

Method (paper section in brackets)
  Trials [2.3, 2.7.1]  continuous blocks (rest EO/EC, meditation, EPROJ) are cut
      into 2.5 s "trials" with an imaginary marker every 2.5 s; n-back trials
      use the real stimulus onsets. Two 1 s epochs per trial: "pre"
      (-1 to 0 s) and "post" (0.25 to 1.25 s). State comparisons average the
      two epochs' PSDs; stimulus comparisons contrast post vs pre.
  PSD [2.7.1]  multitaper with ONE taper (Chronux tapers [TW K] = [1 1]) per
      epoch and electrode, 1 Hz resolution, µV²/Hz, then averaged over trials.
  Artefacts [2.6]  per electrode, a trial is an outlier if its RMS (whole
      -1 to 1.25 s window) is outside 1.5-35 µV or its log-PSD deviates from
      that electrode's trial mean by > 6 SD at any frequency (per condition).
      Electrodes with > 30% outlier trials are bad. A trial is bad (for every
      electrode) if it is an outlier in any good occipital electrode or in
      > 10% of the other good electrodes. Electrodes whose 56-84 Hz PSD rises
      (slope < 0 in the paper's sign convention) are bad. A condition needs
      >= 30 good trials and >= 3 good electrodes in a group.
  Groups [2.7]  the paper's fronto-temporal and occipital groups, restricted
      to the electrodes on this cap (T7/T8 = T3/T4 here).
  Bands [2.7.1, Table 1]  delta 1-3, theta 4-7, alpha 8-12, beta 13-23,
      slow gamma 24-34, broadband gamma 30-80 Hz; also 30-45 and 55-80 Hz
      (the paper's line-noise-free checks). ΔPower = 10·log10(ΣPSD_A / ΣPSD_B).
  FDR [2.8.1]  Benjamini-Hochberg row-wise (one band, across comparisons) and
      table-wide (all bands × comparisons of one group and session);
      * p < .05 uncorrected, † row-wise FDR, bold = table-wide FDR.

Adapted to this experiment (stated in the report)
  * One participant: no group t-tests. Every test is within-person: 95% CI and
    p from a moving-block bootstrap over trials (blocks of 4 consecutive
    trials = 10 s, so slow drifts are not treated as independent).
  * No eye tracker, so the paper's fixation-break rejection is not part of
    this pipeline. Blinks and eye movements are handled by ICA, as in every
    other analysis here. Micro-saccade spike potentials cannot be excluded, so
    posterior broadband gamma in eyes-open conditions is read with care.
  * Data are ICA-cleaned and average-referenced (paper: unipolar, no ICA);
    ICA removed muscle components, which makes gamma more conservative.
  * No gratings: "stimulus-induced" here = n-back stimulus vs pre-stimulus
    (visual letters / auditory tokens), not full-screen gratings.
  * 50 Hz is notch-filtered: bins 47-53 Hz (and 97-100 Hz) are left out of
    every band sum and drawn as gaps.
  * PSD slope at 104-190 Hz [2.7.2] is NOT computed: the checkpoint is
    low-passed at 100 Hz. It would need a separate pass on the raw recording.
  * n-back SOA was 2.2-2.6 s, so a "pre" epoch can overlap the end of the
    previous trial by up to 0.04 s.
  * ses-01 EPROJ was a separate recording with its own ICA; comparisons of
    EPROJ with rest in ses-01 cross two recordings.

Reads only derivatives tables/checkpoints and the recording's marker stream.
Writes only under RESULTS_DIR. Never touches raw data.
"""

import argparse
import datetime
import json
import os
import re
import sys
import warnings
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore', category=DeprecationWarning)
import config_analysis as cfg

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

import output_paths as op

# ---------------------------------------------------------------------------
# method parameters (Biswas et al. 2026) -- change only with a new version
# ---------------------------------------------------------------------------
TRIAL_S = 2.5                  # imaginary-marker spacing in continuous blocks
PRE = (-1.0, 0.0)              # "baseline / spontaneous" epoch
POST = (0.25, 1.25)            # "stimulus" epoch (onset transient skipped)
TAPER_TW, TAPER_K = 1, 1       # Chronux tapers [1 1]: one Slepian taper
FMAX = 100                     # checkpoint is low-passed at 100 Hz
RMS_UV = (1.5, 35.0)           # trial RMS outside this -> outlier
FREQ_SD = 6.0                  # log-PSD deviation (SD) -> outlier
BAD_ELEC_FRAC = 0.30           # electrode bad if more outlier trials than this
OTHER_ELEC_FRAC = 0.10         # trial bad if outlier in more non-occipital electrodes
SLOPE_HZ = (56, 84)            # electrode bad if its PSD rises over this range
MIN_TRIALS = 30
MIN_ELEC = 3
EXCLUDE_HZ = [(47, 53), (97, 100)]   # notch bins: out of band sums, gaps in plots
N_BOOT = 2000
BOOT_BLOCK = 4                 # consecutive trials per bootstrap block (10 s)
SEED = 0

BANDS = [('delta', 'Delta (1–3 Hz)', 1, 3),
         ('theta', 'Theta (4–7 Hz)', 4, 7),
         ('alpha', 'Alpha (8–12 Hz)', 8, 12),
         ('beta', 'Beta (13–23 Hz)', 13, 23),
         ('slow_gamma', 'Slow gamma (24–34 Hz)', 24, 34),
         ('broadband_gamma', 'Broadband gamma (30–80 Hz)', 30, 80),
         ('gamma_30_45', 'Gamma 30–45 Hz', 30, 45),
         ('gamma_55_80', 'Gamma 55–80 Hz', 55, 80)]

PAPER_FT = ['Fp1', 'Fp2', 'AF3', 'AF4', 'AF7', 'AF8', 'F5', 'F6', 'F7', 'F8', 'FC5',
            'FC6', 'FT7', 'FT8', 'T7', 'T8', 'C3', 'C4', 'C5', 'C6', 'TP7', 'TP8']
PAPER_OCC = ['P3', 'P1', 'P2', 'PO3', 'POz', 'PO4', 'O1', 'Oz', 'O2']
ALIASES = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6',
           'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}


def _expand(names):
    return set(names) | {ALIASES[n] for n in names if n in ALIASES}


GROUPS = [('occ', 'Occipital', _expand(PAPER_OCC)),
          ('ft', 'Fronto-temporal', _expand(PAPER_FT))]
OCC_SET = GROUPS[0][2]

# conditions as plotted / compared: key -> (name, stored condition keys, colour, style)
COND = {
    'rest_eo': ('Rest, eyes open', ['rest_eo'], '#009E73', '-'),
    'rest_ec': ('Rest, eyes closed', ['rest_ec'], '#0072B2', '-'),
    'meditation': ('Meditation', ['meditation'], '#CC79A7', '-'),
    'nb0': ('0-back (visual + auditory)', ['vis0', 'aud0'], '#E69F00', '-'),
    'nb2': ('2-back (visual + auditory)', ['vis2', 'aud2'], '#D55E00', '-'),
    'eproj': ('EPROJ', ['eproj'], '#6A3D9A', '-'),
}
COMPARISONS = [
    dict(key='med_ec', title='Meditation − rest EC', a='meditation', b='rest_ec'),
    dict(key='med_eo', title='Meditation − rest EO', a='meditation', b='rest_eo'),
    dict(key='ec_eo', title='Rest EC − rest EO', a='rest_ec', b='rest_eo'),
    dict(key='nb2_nb0', title='2-back − 0-back', a='nb2', b='nb0'),
    dict(key='vis_stim', title='Visual n-back: stimulus − pre-stimulus',
         paired=['vis0', 'vis2']),
    dict(key='aud_stim', title='Auditory n-back: stimulus − pre-stimulus',
         paired=['aud0', 'aud2']),
    dict(key='eproj_eo', title='EPROJ − rest EO', a='eproj', b='rest_eo'),
    dict(key='eproj_ec', title='EPROJ − rest EC', a='eproj', b='rest_ec'),
]
CMP = {c['key']: c for c in COMPARISONS}


# ===========================================================================
# STAGE 1: trial spectra and artefact rejection, once per recording
# ===========================================================================
def _recordings(ses_dir):
    """(kind, checkpoint .fif, log.txt) for every recording of one session."""
    out = []
    fif = os.path.join(ses_dir, 'preprocessed_raw.fif')
    if os.path.exists(fif):
        out.append(('main', fif, os.path.join(ses_dir, 'log.txt')))
    efif = os.path.join(ses_dir, 'eproj', 'eproj_preprocessed_raw.fif')
    if os.path.exists(efif):
        out.append(('eproj', efif, os.path.join(ses_dir, 'eproj', 'log.txt')))
    return out


def _recording_name(log_path):
    if not os.path.exists(log_path):
        return None
    with open(log_path, encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            if line.startswith('file:'):
                return line.split(':', 1)[1].strip()
    return None


def _fix_markers(raw, log_path, sub, ses, say):
    """Re-read markers from the recording with the v2 clock alignment. Refuses
    to go on with the checkpoint's own (v1, up to 5 s late) markers."""
    import FileLoading
    name = _recording_name(log_path)
    path = os.path.join(cfg.DATA_DIR, sub, ses, 'eeg', name) if name else None
    if not path or not os.path.exists(path):
        raise SystemExit(f'Recording not found ({path or "no file: line in " + log_path}). '
                         f'Its markers are needed (the checkpoint holds the old, drifted '
                         f'ones), so nothing was computed for {ses}.')
    ann, note = FileLoading.xdf_annotations(path, raw)
    raw.set_annotations(ann)
    say(f'markers: re-read from {name}: {note}')


def _ann_shift(raw):
    """Annotation onsets -> seconds from the first sample."""
    return raw.first_time if raw.annotations.orig_time is not None else 0.0


def trial_plan(raw, kind):
    """[(condition, segment id, centre time s, stimulus-locked)] in time order.
    Continuous blocks: imaginary markers every TRIAL_S. n-back: real onsets."""
    import Segmentation as S
    T = raw.times[-1]
    sh = _ann_shift(raw)
    plan, seg = [], 0

    def continuous(cond, t0, t1):
        nonlocal seg
        m = t0 - PRE[0]
        while m + POST[1] <= t1:
            plan.append((cond, seg, m, False))
            m += TRIAL_S
        seg += 1

    if kind == 'main':
        for key in ('rest_eo_1', 'rest_eo_2', 'rest_ec_1', 'rest_ec_2', 'meditation'):
            on = cfg.CONDITION_MARKERS.get(key)
            pairs = S._pairs(raw, on) if on else []
            if pairs:
                t0, t1 = pairs[0]
                continuous(re.sub(r'_\d$', '', key), t0 - sh, min(t1 - sh, T))
        for load, on_name in (('0', 'trc_block0back_ON'), ('2', 'trc_block2back_ON')):
            for t0, t1 in S._pairs(raw, on_name):
                toks = S.block_tokens(raw, t0, t1)
                if not toks:
                    print(f'[gamma] n-back block at {t0:.0f} s has no stimulus markers; skipped')
                    continue
                mod = Counter(m for _, m, _ in toks).most_common(1)[0][0]
                cond = ('vis' if mod == 'visual' else 'aud') + load
                a, b = t0 - sh, min(t1 - sh, T)
                for on, _, _ in toks:
                    c = on - sh
                    if c + PRE[0] >= a and c + POST[1] <= b:
                        plan.append((cond, seg, c, True))
                seg += 1
    for t0, t1 in S.eproj_windows(raw):
        continuous('eproj', t0 - sh, min(t1 - sh, T))
    plan.sort(key=lambda r: r[2])
    return plan


def taper(n):
    from scipy.signal.windows import dpss
    w = np.atleast_2d(dpss(n, TAPER_TW, Kmax=TAPER_K))
    return w / np.sqrt((w ** 2).sum(1, keepdims=True))


def epoch_psd(x, fs, tapers):
    """x (..., n) in µV -> one-sided PSD (µV²/Hz), mean over tapers."""
    x = x - x.mean(-1, keepdims=True)
    X = np.fft.rfft(x[..., None, :] * tapers, axis=-1)
    p = (np.abs(X) ** 2).mean(-2) / fs
    p[..., 1:] *= 2
    if x.shape[-1] % 2 == 0:
        p[..., -1] /= 2
    return p


def trial_spectra(raw, plan):
    """Per trial: PSD of the pre and post epochs for every EEG channel and the
    RMS of the whole -1..1.25 s window."""
    import mne
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    ch = [raw.ch_names[p] for p in picks]
    fs = raw.info['sfreq']
    n = int(round(fs * (PRE[1] - PRE[0])))
    tp = taper(n)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    keep = freqs <= FMAX
    a0 = int(round(PRE[0] * fs))
    b0 = int(round(POST[0] * fs)) - a0
    span = int(round(POST[1] * fs)) - a0
    data = raw.get_data(picks=picks)          # V
    N = len(plan)
    psd = np.empty((N, 2, len(ch), int(keep.sum())), np.float32)
    rms = np.empty((N, len(ch)), np.float32)
    for i, (_, _, t, _) in enumerate(plan):
        s = int(round(t * fs)) + a0
        x = data[:, s:s + span] * 1e6           # µV
        psd[i, 0] = epoch_psd(x[:, :n], fs, tp)[:, keep]
        psd[i, 1] = epoch_psd(x[:, b0:b0 + n], fs, tp)[:, keep]
        xc = x - x.mean(1, keepdims=True)
        rms[i] = np.sqrt((xc ** 2).mean(1))
    return ch, freqs[keep], psd, rms


def _fmask(freqs, lo=1, hi=FMAX):
    m = (freqs >= lo) & (freqs <= hi)
    for a, b in EXCLUDE_HZ:
        m &= ~((freqs >= a) & (freqs <= b))
    return m


def reject(conds, ch, freqs):
    """The paper's rules (Section 2.6). conds: {cond: dict(psd, rms)}.
    Returns per-condition good-trial masks and QC info (incl. good electrodes)."""
    fm = _fmask(freqs)
    outl = {}
    for c, d in conds.items():
        o = (d['rms'] < RMS_UV[0]) | (d['rms'] > RMS_UV[1])
        if len(d['rms']) > 2:
            L = np.log10(np.maximum(d['psd'].astype(float).mean(1)[..., fm], 1e-30))
            sd = L.std(0, ddof=1)
            z = np.abs(L - L.mean(0)) / np.where(sd > 0, sd, np.inf)
            o |= (z > FREQ_SD).any(-1)
        outl[c] = o
    allo = np.concatenate([outl[c] for c in conds])
    frac = allo.mean(0) if len(allo) else np.zeros(len(ch))
    bad_frac = frac > BAD_ELEC_FRAC

    # slope 56-84 Hz on each electrode's mean PSD over its non-outlier trials
    sm = (freqs >= SLOPE_HZ[0]) & (freqs <= SLOPE_HZ[1])
    tot = np.zeros((len(ch), int(sm.sum())))
    cnt = np.zeros(len(ch))
    for c, d in conds.items():
        ok = ~outl[c]
        P = d['psd'].astype(float).mean(1)[..., sm]          # (n, ch, f)
        tot += (P * ok[..., None]).sum(0)
        cnt += ok.sum(0)
    exponent = np.full(len(ch), np.nan)
    for j in range(len(ch)):
        if cnt[j] > 0:
            slope = np.polyfit(np.log10(freqs[sm]), np.log10(tot[j] / cnt[j]), 1)[0]
            exponent[j] = -slope
    bad_slope = exponent < 0
    good_ch = ~bad_frac & ~bad_slope

    occ = np.array([good_ch[j] and ch[j] in OCC_SET for j in range(len(ch))])
    oth = good_ch & ~occ
    out = {}
    for c in conds:
        o = outl[c]
        bad = o[:, occ].any(1) | (o[:, oth].sum(1) > OTHER_ELEC_FRAC * max(1, oth.sum()))
        out[c] = ~bad
    info = dict(outlier_frac=frac, exponent=exponent, bad_frac=bad_frac,
                bad_slope=bad_slope, good_ch=good_ch)
    return out, info


def stage1(sub_dir, sub, ses, redo=False):
    """Trial spectra + rejection for every recording of one session (cached)."""
    import mne
    ses_dir = os.path.join(sub_dir, ses)
    gdir = os.path.join(ses_dir, 'gamma')
    recs = _recordings(ses_dir)
    if not recs:
        print(f'[gamma] {ses}: no preprocessed checkpoint; run run_analysis.py first.')
        return False
    todo = [r for r in recs
            if redo or not os.path.exists(os.path.join(gdir, f'trials_{r[0]}.npz'))]
    if not todo:
        print(f'[gamma] {ses}: trial spectra already computed ({gdir}); reused.')
        return True
    os.makedirs(gdir, exist_ok=True)
    log = open(os.path.join(gdir, 'log.txt'), 'a', encoding='utf-8')

    def say(msg):
        print(f'[gamma] {msg}')
        log.write(msg + '\n')
        log.flush()

    qc_rows = []
    qc_path = os.path.join(gdir, 'qc.tsv')
    if os.path.exists(qc_path):
        old = pd.read_csv(qc_path, sep='\t')
        qc_rows = old[~old['recording'].isin([k for k, *_ in todo])].to_dict('records')
    for kind, fif, logp in todo:
        say(f'=== {sub} {ses} {kind}: {datetime.datetime.now():%Y-%m-%d %H:%M} ===')
        say(f'checkpoint: {os.path.relpath(fif, sub_dir)} (preprocessing and ICA NOT re-run)')
        raw = mne.io.read_raw_fif(fif, preload=True, verbose='error')
        _fix_markers(raw, logp, sub, ses, say)
        plan = trial_plan(raw, kind)
        if not plan:
            say(f'{kind}: no analysable blocks; nothing written')
            continue
        ch, freqs, psd, rms = trial_spectra(raw, plan)
        say(f'{kind}: {len(plan)} trials, {len(ch)} electrodes, PSD 0-{FMAX} Hz at '
            f'{freqs[1] - freqs[0]:.2f} Hz; median trial RMS {np.median(rms):.1f} µV')
        names = sorted({p[0] for p in plan})
        idx = {c: np.array([i for i, p in enumerate(plan) if p[0] == c]) for c in names}
        conds = {c: dict(psd=psd[ix], rms=rms[ix]) for c, ix in idx.items()}
        masks, info = reject(conds, ch, freqs)
        bad = [c for c, g in zip(ch, info['good_ch']) if not g]
        say(f'{kind}: bad electrodes: {bad or "none"} '
            f'(>{BAD_ELEC_FRAC:.0%} outlier trials: '
            f'{[c for c, b in zip(ch, info["bad_frac"]) if b] or "none"}; '
            f'PSD rising over {SLOPE_HZ[0]}-{SLOPE_HZ[1]} Hz: '
            f'{[c for c, b in zip(ch, info["bad_slope"]) if b] or "none"})')
        arrays = dict(ch_names=np.array(ch), freqs=freqs, good_ch=info['good_ch'],
                      outlier_frac=info['outlier_frac'], exponent_56_84=info['exponent'])
        for c, ix in idx.items():
            arrays[f'{c}__psd'] = conds[c]['psd']
            arrays[f'{c}__seg'] = np.array([plan[i][1] for i in ix])
            arrays[f'{c}__time'] = np.array([plan[i][2] for i in ix])
            arrays[f'{c}__stim'] = np.array([plan[i][3] for i in ix])
            g = masks[c]
            arrays[f'{c}__good'] = g
            n = len(ix)
            say(f'  {c:10s} {n:4d} trials: rejected {int((~g).sum()):3d} '
                f'({(~g).mean():.0%}), kept {int(g.sum())}')
            qc_rows.append(dict(recording=kind, condition=c, trials=n,
                                rejected=int((~g).sum()),
                                rejected_pct=round(100 * float((~g).mean()), 1),
                                kept=int(g.sum()),
                                bad_electrodes=' '.join(bad),
                                median_rms_uv=round(float(np.median(conds[c]['rms'])), 2)))
        meta = dict(subject=sub, session=ses, recording=kind,
                    recording_file=_recording_name(logp), conditions=names,
                    made=f'{datetime.datetime.now():%Y-%m-%d %H:%M}',
                    params=dict(TRIAL_S=TRIAL_S, PRE=PRE, POST=POST, TAPERS=[TAPER_TW, TAPER_K],
                                RMS_UV=RMS_UV, FREQ_SD=FREQ_SD, BAD_ELEC_FRAC=BAD_ELEC_FRAC,
                                OTHER_ELEC_FRAC=OTHER_ELEC_FRAC, SLOPE_HZ=SLOPE_HZ))
        arrays['meta'] = np.array(json.dumps(meta))
        np.savez_compressed(os.path.join(gdir, f'trials_{kind}.npz'), **arrays)
        pd.DataFrame({'electrode': ch, 'good': info['good_ch'],
                      'outlier_trial_fraction': np.round(info['outlier_frac'], 3),
                      'exponent_56_84Hz': np.round(info['exponent'], 3)}).to_csv(
            os.path.join(gdir, f'electrodes_{kind}.tsv'), sep='\t', index=False)
        say(f'{kind}: wrote trials_{kind}.npz')
        del raw
    pd.DataFrame(qc_rows).to_csv(qc_path, sep='\t', index=False)
    log.close()
    return True


# ===========================================================================
# STAGE 2: statistics
# ===========================================================================
def load_session(ses_dir):
    gdir = os.path.join(ses_dir, 'gamma')
    out = {'conds': {}, 'freqs': None, 'meta': []}
    for fn in sorted(os.listdir(gdir)):
        if not (fn.startswith('trials_') and fn.endswith('.npz')):
            continue
        z = np.load(os.path.join(gdir, fn))
        meta = json.loads(str(z['meta']))
        out['meta'].append(meta)
        out['freqs'] = z['freqs']
        ch = [str(c) for c in z['ch_names']]
        for c in meta['conditions']:
            out['conds'][c] = dict(psd=z[f'{c}__psd'], seg=z[f'{c}__seg'],
                                   good=z[f'{c}__good'],
                                   ch=ch, good_ch=z['good_ch'], rec=meta['recording'])
    qc = os.path.join(gdir, 'qc.tsv')
    out['qc'] = pd.read_csv(qc, sep='\t') if os.path.exists(qc) else pd.DataFrame()
    return out


def _keep(c):
    return c['good']


def _sel(P, epoch):
    """P (n, 2, ...) -> (n, ...) for 'both' (mean of epochs), 'pre' or 'post'."""
    return P.mean(1) if epoch == 'both' else P[:, 0 if epoch == 'pre' else 1]


def group_trials(sd, keys, group, epoch):
    """Trials x frequency PSD averaged over the group's good electrodes, the
    segment id of each trial, and the number of electrodes. None (with a
    reason) when the paper's minimum of trials / electrodes is not met."""
    Xs, segs, nel = [], [], []
    why = None
    for k, key in enumerate(keys):
        c = sd['conds'].get(key)
        if c is None:
            continue
        g = [i for i, n in enumerate(c['ch']) if c['good_ch'][i] and n in group]
        if len(g) < MIN_ELEC:
            why = f'{len(g)} good electrodes (< {MIN_ELEC})'
            continue
        keep = _keep(c)
        P = c['psd'][keep][:, :, g, :].astype(float).mean(2)
        Xs.append(_sel(P, epoch))
        segs.append(c['seg'][keep] + 10000 * k)
        nel.append(len(g))
    if not Xs:
        return None, why or 'condition absent'
    X = np.concatenate(Xs)
    if len(X) < MIN_TRIALS:
        return None, f'{len(X)} good trials (< {MIN_TRIALS})'
    return (X, np.concatenate(segs), min(nel)), None


def boot_weights(seg, rng, n_boot=None, L=BOOT_BLOCK):
    """Moving-block bootstrap weights (n_boot x n): blocks of L consecutive
    trials, resampled within each recording segment, rows sum to 1."""
    n_boot = n_boot or N_BOOT
    W = np.zeros((n_boot, len(seg)))
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        ns = len(idx)
        Ls = min(L, ns)
        nb = -(-ns // Ls)
        st = rng.integers(0, ns - Ls + 1, size=(n_boot, nb))
        pos = (st[:, :, None] + np.arange(Ls)).reshape(n_boot, -1)[:, :ns]
        np.add.at(W, (np.repeat(np.arange(n_boot), ns), idx[pos].ravel()), 1)
    return W / W.sum(1, keepdims=True)


def boot_p(D):
    """Two-sided bootstrap p for 'difference = 0' (per column)."""
    lo, hi = (D <= 0).mean(0), (D >= 0).mean(0)
    return np.maximum(np.minimum(1.0, 2 * np.minimum(lo, hi)), 1.0 / len(D))


def band_mask(freqs, lo, hi):
    return _fmask(freqs, lo, hi)


def spectrum(sd, ckey, group, rng):
    """Mean PSD with 95% bootstrap CI (log10 µV²/Hz) for one condition/group."""
    got, why = group_trials(sd, COND[ckey][1], group, 'both')
    if got is None:
        return None, why
    X, seg, nel = got
    B = boot_weights(seg, rng) @ X
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    return dict(m=np.log10(X.mean(0)), lo=np.log10(lo), hi=np.log10(hi),
                n=len(X), nel=nel), None


def compare(sd, cmp, group, rng, freqs):
    """ΔPower(f) and per band, 10·log10(A/B), with bootstrap CI and p."""
    if 'paired' in cmp:
        a, why_a = group_trials(sd, cmp['paired'], group, 'post')
        b, why_b = group_trials(sd, cmp['paired'], group, 'pre')
        if a is None or b is None:
            return None, why_a or why_b
        W = boot_weights(a[1], rng)
        A, B = W @ a[0], W @ b[0]
    else:
        a, why_a = group_trials(sd, COND[cmp['a']][1], group, 'both')
        b, why_b = group_trials(sd, COND[cmp['b']][1], group, 'both')
        if a is None or b is None:
            return None, (f"{COND[cmp['a']][0]}: {why_a}" if a is None
                          else f"{COND[cmp['b']][0]}: {why_b}")
        A = boot_weights(a[1], rng) @ a[0]
        B = boot_weights(b[1], rng) @ b[0]
    ma, mb = a[0].mean(0), b[0].mean(0)
    D = 10 * np.log10(A / B)
    lo, hi = np.percentile(D, [2.5, 97.5], axis=0)
    res = dict(d=10 * np.log10(ma / mb), lo=lo, hi=hi, p=boot_p(D),
               nA=len(a[0]), nB=len(b[0]), nel=min(a[2], b[2]), bands={})
    for name, _, f0, f1 in BANDS:
        m = band_mask(freqs, f0, f1)
        BD = 10 * np.log10(A[:, m].sum(1) / B[:, m].sum(1))
        res['bands'][name] = (float(10 * np.log10(ma[m].sum() / mb[m].sum())),
                              *np.percentile(BD, [2.5, 97.5]), float(boot_p(BD[:, None])[0]))
    return res, None


def chan_mean(sd, keys, epoch):
    """{electrode: mean PSD over good trials} (bad electrodes left out)."""
    tot, cnt = {}, {}
    for key in keys:
        c = sd['conds'].get(key)
        if c is None:
            continue
        keep = _keep(c)
        X = _sel(c['psd'][keep].astype(float), epoch)        # (n, ch, f)
        for j, n in enumerate(c['ch']):
            if c['good_ch'][j]:
                tot[n] = tot.get(n, 0) + X[:, j].sum(0)
                cnt[n] = cnt.get(n, 0) + len(X)
    return {n: tot[n] / cnt[n] for n in tot if cnt[n] >= MIN_TRIALS}


def chan_delta(sd, cmp, freqs, f0, f1):
    """Per-electrode ΔPower (dB) in one band, as a Series (for scalp maps)."""
    if 'paired' in cmp:
        A, B = chan_mean(sd, cmp['paired'], 'post'), chan_mean(sd, cmp['paired'], 'pre')
    else:
        A, B = chan_mean(sd, COND[cmp['a']][1], 'both'), chan_mean(sd, COND[cmp['b']][1], 'both')
    m = band_mask(freqs, f0, f1)
    common = [n for n in A if n in B]
    if not common:
        return None
    return pd.Series({n: 10 * np.log10(A[n][m].sum() / B[n][m].sum()) for n in common})


def bh(p):
    """Benjamini-Hochberg adjusted p (NaN kept)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    ps = p[ok]
    order = np.argsort(ps)
    r = ps[order] * m / np.arange(1, m + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(r, 1)
    q[ok] = out
    return q


def stats_session(sd, s_index):
    freqs = sd['freqs']
    rng = np.random.default_rng([SEED, s_index])
    R = {'spec': {}, 'cmp': {}, 'why': {}}
    for gkey, _, gset in GROUPS:
        for ck in COND:
            R['spec'][(ck, gkey)], R['why'][('spec', ck, gkey)] = spectrum(sd, ck, gset, rng)
        for c in COMPARISONS:
            R['cmp'][(c['key'], gkey)], R['why'][(c['key'], gkey)] = compare(sd, c, gset, rng, freqs)
    rows = []
    for gkey, gname, _ in GROUPS:
        for c in COMPARISONS:
            r = R['cmp'][(c['key'], gkey)]
            for name, label, f0, f1 in BANDS:
                d, lo, hi, p = r['bands'][name] if r else (np.nan,) * 4
                rows.append(dict(group=gname, comparison=c['title'], cmp_key=c['key'],
                                 band=label, band_key=name, delta_db=d, ci_low=lo,
                                 ci_high=hi, p=p, n_trials_A=r['nA'] if r else np.nan,
                                 n_trials_B=r['nB'] if r else np.nan,
                                 n_electrodes=r['nel'] if r else np.nan,
                                 not_tested_because=R['why'][(c['key'], gkey)] or ''))
    T = pd.DataFrame(rows)
    T['q_rowwise'] = np.nan
    T['q_tablewide'] = np.nan
    for g in T['group'].unique():
        gi = T['group'] == g
        T.loc[gi, 'q_tablewide'] = bh(T.loc[gi, 'p'])
        for b in T['band_key'].unique():
            bi = gi & (T['band_key'] == b)
            if T.loc[bi, 'p'].notna().sum() >= 2:
                T.loc[bi, 'q_rowwise'] = bh(T.loc[bi, 'p'])
    R['table'] = T
    return R


# ===========================================================================
# figures
# ===========================================================================
def _gap(f, y):
    y = np.array(y, float)
    y[~_fmask(f, 0, FMAX + 1)] = np.nan
    return y


def _sigbar(ax, f, p, level, colour_hi='k', colour_lo='#9CA3AF'):
    """Paper-style bars on the x axis: grey p < .05, black p < .01 (uncorrected)."""
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    y0 = 0.015 + 0.04 * level
    for fi, pi in zip(f, p):
        if np.isfinite(pi) and pi < 0.05 and _fmask(np.array([fi]), 0, FMAX + 1)[0]:
            ax.add_patch(Rectangle((fi - 0.5, y0), 1.0, 0.03, transform=tr, lw=0,
                                   color=colour_hi if pi < 0.01 else colour_lo))


def _logx(ax):
    ax.set_xscale('log')
    ax.set_xlim(1, FMAX)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(['1', '2', '5', '10', '20', '50', '100'])


def fig_psd_all(S, freqs, sessions):
    import hypothesis_figures as pp
    with plt.rc_context(pp.POSTER):
        fig = plt.figure(figsize=(16, 4.6 * len(sessions) + 2.4), layout='constrained')
        gs = fig.add_gridspec(len(sessions), 2)
        for i, s in enumerate(sessions):
            for j, (gkey, gname, _) in enumerate(GROUPS):
                ax = fig.add_subplot(gs[i, j])
                ax.axvspan(30, 80, color='#CFF4FC', alpha=0.6, lw=0, zorder=0)
                nel = []
                for ck, (name, _, col, ls) in COND.items():
                    sp = S[s]['spec'][(ck, gkey)]
                    if sp is None:
                        continue
                    ax.fill_between(freqs, _gap(freqs, sp['lo']), _gap(freqs, sp['hi']),
                                    color=col, alpha=0.2, lw=0)
                    ax.plot(freqs, _gap(freqs, sp['m']), color=col, ls=ls, lw=1.8,
                            label=f'{name} (n={sp["n"]})')
                    nel.append(sp['nel'])
                _logx(ax)
                ax.set_xlabel('Frequency (Hz)')
                ax.set_ylabel('Power (log₁₀ µV²/Hz)')
                ax.set_title(f'{gname} group' + (f' ({min(nel)} electrodes)' if nel else ''),
                             color=pp.INK)
                pp._style(ax)
                ax.legend(frameon=False, fontsize=9, loc='upper right')
                if j == 0:
                    pp._row_label(ax, s)
        pp._title(fig, 'Gamma · Power spectra of every condition, occipital and fronto-temporal groups',
                  'Single-taper multitaper PSD of 1 s epochs (1 Hz resolution), mean over good '
                  'trials and good electrodes; shading = 95% moving-block bootstrap CI over trials '
                  '(n = trials). Cyan = broadband gamma 30–80 Hz. Gaps at 47–53 and 97–100 Hz = '
                  'mains notch. Method: Biswas et al. 2026, Imaging Neuroscience.')
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    return fig


def fig_meditation(S, freqs, sessions):
    """Paper Fig. 2C analogue: meditation vs eyes-closed and eyes-open rest."""
    import hypothesis_figures as pp
    curves = [('meditation', '-'), ('rest_ec', '--'), ('rest_eo', ':')]
    with plt.rc_context(pp.POSTER):
        fig = plt.figure(figsize=(16, 4.6 * len(sessions) + 2.4), layout='constrained')
        gs = fig.add_gridspec(len(sessions), 2)
        for i, s in enumerate(sessions):
            for j, (gkey, gname, _) in enumerate(GROUPS):
                ax = fig.add_subplot(gs[i, j])
                ax.axvspan(30, 80, color='#CFF4FC', alpha=0.6, lw=0, zorder=0)
                for ck, ls in curves:
                    sp = S[s]['spec'][(ck, gkey)]
                    if sp is None:
                        continue
                    name, _, col, _ = COND[ck]
                    ax.fill_between(freqs, _gap(freqs, sp['lo']), _gap(freqs, sp['hi']),
                                    color=col, alpha=0.2, lw=0)
                    ax.plot(freqs, _gap(freqs, sp['m']), color=col, ls=ls, lw=2.0,
                            label=f'{name} (n={sp["n"]})')
                r = S[s]['cmp'][('med_ec', gkey)]
                if r is not None:
                    _sigbar(ax, freqs, r['p'], 0)
                _logx(ax)
                ax.set_xlabel('Frequency (Hz)')
                ax.set_ylabel('Power (log₁₀ µV²/Hz)')
                ax.set_title(f'{gname} group', color=pp.INK)
                pp._style(ax)
                ax.legend(frameon=False, fontsize=10, loc='upper right')
                if j == 0:
                    pp._row_label(ax, s)
        pp._title(fig, 'Gamma · Meditation vs rest (eyes closed, eyes open)',
                  'As Biswas et al. 2026 Fig. 2C. Mean PSD ± 95% bootstrap CI. Bars on the x axis: '
                  'meditation vs eyes-closed rest (the eye-matched rest; meditation was done with '
                  'eyes closed), grey p < .05, black p < .01, per frequency, uncorrected. Cyan = '
                  '30–80 Hz.')
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    return fig


CHANGE_COLS = ['med_ec', 'nb2_nb0', 'vis_stim', 'eproj_eo']
GROUP_COL = {'occ': '#0891B2', 'ft': '#EA580C'}


def fig_change(S, freqs, sessions):
    """Paper Fig. 3C/4C analogue: ΔPower(f) for the main contrasts."""
    import hypothesis_figures as pp
    with plt.rc_context(pp.POSTER):
        fig = plt.figure(figsize=(24, 4.4 * len(sessions) + 2.4), layout='constrained')
        gs = fig.add_gridspec(len(sessions), len(CHANGE_COLS))
        first = None
        for i, s in enumerate(sessions):
            for j, key in enumerate(CHANGE_COLS):
                ax = fig.add_subplot(gs[i, j], sharey=first)
                first = first or ax
                stim = 'paired' in CMP[key]
                ax.axvspan(*((24, 34) if stim else (30, 80)), color='#FCE7F3' if stim else '#CFF4FC',
                           alpha=0.7, lw=0, zorder=0)
                ax.axhline(0, color='#9CA3AF', lw=0.9)
                drawn = False
                for lvl, (gkey, gname, _) in enumerate(GROUPS):
                    r = S[s]['cmp'][(key, gkey)]
                    if r is None:
                        continue
                    col = GROUP_COL[gkey]
                    ax.fill_between(freqs, _gap(freqs, r['lo']), _gap(freqs, r['hi']),
                                    color=col, alpha=0.2, lw=0)
                    ax.plot(freqs, _gap(freqs, r['d']), color=col, lw=1.8, label=gname)
                    _sigbar(ax, freqs, r['p'], lvl, colour_hi=col, colour_lo=col + '66')
                    drawn = True
                if not drawn:
                    why = S[s]['why'].get((key, 'occ')) or 'not available'
                    ax.text(0.5, 0.5, f'not tested:\n{why}', transform=ax.transAxes,
                            ha='center', va='center', color=pp.MUTED)
                ax.set_xlim(1, FMAX)
                ax.set_xlabel('Frequency (Hz)')
                ax.set_ylabel('Change in power (dB)')
                ax.set_title(CMP[key]['title'], color=pp.INK, fontsize=12)
                pp._style(ax)
                if i == 0 and j == 0 and drawn:
                    ax.legend(frameon=False, loc='upper right')
                if j == 0:
                    pp._row_label(ax, s)
        pp._title(fig, 'Gamma · Change in power, 10·log₁₀(A / B), per frequency',
                  'As Biswas et al. 2026 Fig. 3C. Line = ΔPower, shading = 95% moving-block bootstrap '
                  'CI over trials; bars on the x axis (lower row occipital, upper row fronto-temporal): '
                  'faint p < .05, solid p < .01, uncorrected. Cyan = 30–80 Hz broadband gamma; pink = '
                  '24–34 Hz slow gamma. Stimulus contrasts: n-back stimulus epoch (0.25–1.25 s) vs '
                  'pre-stimulus (−1–0 s) of the same trials.')
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    return fig


MAP_MIN_DB = 0.5
MAP_COLS = [('broadband_gamma', 'med_ec'), ('broadband_gamma', 'med_eo'),
            ('broadband_gamma', 'nb2_nb0'), ('broadband_gamma', 'eproj_eo'),
            ('slow_gamma', 'vis_stim')]


def fig_maps(S, sessions):
    import hypothesis_figures as pp
    band = {b[0]: b for b in BANDS}
    lim = {}
    for col in MAP_COLS:
        vals = [S[s]['maps'][col] for s in sessions if S[s]['maps'].get(col) is not None]
        # floor of ±0.5 dB, so a column with no effect is not stretched to make
        # noise look like a pattern
        lim[col] = max(pp._lim(vals), MAP_MIN_DB) if vals else 1.0
    with plt.rc_context(pp.POSTER):
        fig = plt.figure(figsize=(4.2 * len(MAP_COLS), 4.1 * len(sessions) + 2.8),
                         layout='constrained')
        gs = fig.add_gridspec(len(sessions), len(MAP_COLS))
        cols = {}
        for i, s in enumerate(sessions):
            for j, col in enumerate(MAP_COLS):
                bkey, ckey = col
                ax = fig.add_subplot(gs[i, j])
                ser = S[s]['maps'].get(col)
                circle = OCC_SET if bkey == 'slow_gamma' else GROUPS[1][2]
                im = pp.topo(ax, ser, (-lim[col], lim[col]), 'RdBu_r', circle) \
                    if ser is not None and len(ser) >= 3 else None
                if im is None:
                    ax.axis('off')
                    ax.text(0.5, 0.5, 'not available', ha='center', va='center',
                            transform=ax.transAxes, color=pp.MUTED)
                else:
                    cols.setdefault(col, []).append(ax)
                    cols[(col, 'im')] = im
                ax.set_title(f'{band[bkey][1]}\n{CMP[ckey]["title"]}', color=pp.INK, fontsize=11)
                if j == 0:
                    pp._row_label(ax, s)
        for col in MAP_COLS:
            if (col, 'im') in cols:
                pp._cbar(fig, cols[(col, 'im')], cols[col], 'ΔPower (dB)')
        pp._title(fig, 'Gamma · Scalp maps of the change in power',
                  'Per electrode, ΔPower = 10·log₁₀(ΣPSD_A / ΣPSD_B) over the band (notch bins '
                  'excluded), good electrodes and trials only; one colour scale per column (at '
                  f'least ±{MAP_MIN_DB} dB); red = '
                  'higher in the first-named condition. Circled: fronto-temporal group (broadband '
                  'columns) or occipital group (slow-gamma column).')
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.88))
    return fig


# ===========================================================================
# report
# ===========================================================================
def _fmt_p(p):
    if not np.isfinite(p):
        return ''
    return f'≤ {1.0 / N_BOOT:.4f}' if p <= 1.0 / N_BOOT else f'{p:.3f}'


def _cell(r):
    if not np.isfinite(r['delta_db']):
        return f'<td class="na" title="{r["not_tested_because"]}">–</td>'
    mark = ('*' if r['p'] < 0.05 else '') + ('†' if r['q_rowwise'] < 0.05 else '')
    txt = (f'{r["delta_db"]:+.2f} dB<br><span class="ci">[{r["ci_low"]:+.2f}, '
           f'{r["ci_high"]:+.2f}]</span><br>p {_fmt_p(r["p"])}{mark}')
    if r['q_tablewide'] < 0.05:
        txt = f'<b>{txt}</b>'
    return f'<td>{txt}</td>'


def write_html(out, prefix, sub, sessions, S, figs, groups_present, ses_notes):
    h = ['<!doctype html><meta charset="utf-8">',
         f'<title>{sub} gamma</title>',
         '<style>body{font:15px system-ui,Arial,sans-serif;max-width:1250px;margin:2rem auto;'
         'padding:0 1rem;color:#1F2937;background:#fff}h2{margin-top:2.2rem}'
         'table{border-collapse:collapse;font-size:12.5px;margin:.6rem 0}'
         'td,th{border:1px solid #E5E7EB;padding:4px 6px;text-align:center;vertical-align:top}'
         'th{background:#F3F4F6}td.na{color:#9CA3AF}.ci{color:#6B7280}.d{color:#6B7280}'
         'img{max-width:100%;border:1px solid #E5E7EB;margin:.5rem 0}li{margin:.25rem 0}</style>',
         f'<h1>{sub}: gamma, sessions {", ".join(sessions)}</h1>',
         f'<p class="d">Made {datetime.datetime.now():%Y-%m-%d %H:%M} by gamma_analysis.py. '
         'Pipeline: the gamma analysis of Biswas, Aggarwal, Sharma &amp; Ray (2026), '
         '<i>Simultaneous enhancement of stimulus-induced and stimulus-free gamma in open-eye '
         'meditators</i>, Imaging Neuroscience 4, doi:10.1162/IMAG.a.1145, adapted to this '
         'experiment (see the end of this page).</p>',
         '<h2>Electrode groups on this cap</h2><ul>']
    for gname, chans in groups_present:
        h.append(f'<li><b>{gname}</b>: {", ".join(chans) or "none"}</li>')
    h.append('</ul><p class="d">Paper electrodes not on this 32-channel cap are absent; '
             'bad electrodes are removed per recording (see the QC table).</p>')
    h.append('<h2>Figures</h2>')
    for title, fn in figs:
        h.append(f'<h3>{title}</h3><a href="{fn}.pdf"><img src="{fn}.png" alt="{title}"></a>')

    h.append('<h2>Statistics (as Table 1 of the paper, within this person)</h2>'
             '<p class="d">ΔPower = 10·log₁₀(ΣPSD_A/ΣPSD_B) in dB, 95% moving-block bootstrap CI '
             f'over trials ({N_BOOT} resamples, blocks of {BOOT_BLOCK} trials), two-sided bootstrap '
             'p. <b>*</b> p &lt; .05 uncorrected; <b>†</b> significant after row-wise FDR (one band '
             'across comparisons); <b>bold</b> significant after table-wide FDR (all cells of '
             'one group and session). "–" = not tested (hover for the reason).</p>')
    for s in sessions:
        T = S[s]['table']
        h.append(f'<h3>{s}</h3>')
        if ses_notes.get(s):
            h.append(f'<p class="d">{ses_notes[s]}</p>')
        for gname in T['group'].unique():
            G = T[T['group'] == gname]
            cmps = list(dict.fromkeys(G['comparison']))
            h.append(f'<p><b>{gname} group</b></p><table><tr><th>Band</th>'
                     + ''.join(f'<th>{c}</th>' for c in cmps) + '</tr>')
            for band in dict.fromkeys(G['band']):
                row = G[G['band'] == band].set_index('comparison')
                h.append(f'<tr><th>{band}</th>' + ''.join(_cell(row.loc[c]) for c in cmps) + '</tr>')
            h.append('</table>')

    if len(sessions) > 1:
        h.append('<h2>Does it replicate across sessions?</h2><p class="d">For each contrast, '
                 'band and group: in how many sessions the effect was significant (p &lt; .05, '
                 'uncorrected) and in which direction. With one person, replication across '
                 'sessions is the strongest evidence available.</p><table><tr><th>Group</th>'
                 '<th>Contrast</th><th>Band</th>' + ''.join(f'<th>{s}</th>' for s in sessions)
                 + '<th>Same-sign significant</th></tr>')
        T0 = S[sessions[0]]['table']
        for _, r0 in T0.iterrows():
            if r0['band_key'] not in ('slow_gamma', 'broadband_gamma', 'gamma_55_80'):
                continue
            cells, signs = [], []
            for s in sessions:
                T = S[s]['table']
                r = T[(T['group'] == r0['group']) & (T['cmp_key'] == r0['cmp_key'])
                      & (T['band_key'] == r0['band_key'])].iloc[0]
                if np.isfinite(r['delta_db']):
                    sig = r['p'] < 0.05
                    cells.append(f'{r["delta_db"]:+.2f}' + ('*' if sig else ''))
                    if sig:
                        signs.append(np.sign(r['delta_db']))
                else:
                    cells.append('–')
            agree = max(signs.count(1), signs.count(-1)) if signs else 0
            h.append(f'<tr><td>{r0["group"]}</td><td>{r0["comparison"]}</td><td>{r0["band"]}</td>'
                     + ''.join(f'<td>{c}</td>' for c in cells) + f'<td>{agree} of {len(sessions)}</td></tr>')
        h.append('</table>')

    h.append('<h2>Quality control (trial and electrode rejection)</h2>')
    for s in sessions:
        qc = S[s]['qc']
        if len(qc):
            h.append(f'<h3>{s}</h3>' + qc.to_html(index=False, border=0))
    h.append(f'<h2>Method, and how it was adapted to this experiment</h2><pre style="white-space:pre-wrap;'
             f'font-size:12.5px">{__doc__.split("Method (paper section in brackets)")[1].split("Reads only")[0]}</pre>')
    path = op.check_path(os.path.join(out, f'{prefix}gamma_report.html'))
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(h))
    return path


# ===========================================================================
# driver
# ===========================================================================
def _sessions(sub_dir):
    return sorted(d for d in os.listdir(sub_dir)
                  if re.fullmatch(r'ses-\d+', d)
                  and os.path.exists(os.path.join(sub_dir, d, 'preprocessed_raw.fif')))


def build(results_dir, sub, want=None, redo=False):
    sub_dir = os.path.join(results_dir, sub)
    have = _sessions(sub_dir)
    sessions = have if not want else [s for s in sorted(want) if s in have]
    missing = [s for s in (want or []) if s not in have]
    if missing:
        print(f'[gamma] {sub}: no preprocessed checkpoint for {", ".join(missing)}; skipped those.')
    if not sessions:
        print(f'[gamma] {sub}: nothing to analyse.')
        return None
    for s in sessions:
        stage1(sub_dir, sub, s, redo=redo)
    sessions = [s for s in sessions
                if os.path.isdir(os.path.join(sub_dir, s, 'gamma'))
                and any(f.endswith('.npz') for f in os.listdir(os.path.join(sub_dir, s, 'gamma')))]
    if not sessions:
        return None

    print(f'[gamma] statistics ({N_BOOT} bootstrap resamples) ...')
    S, freqs, notes = {}, None, {}
    groups_present = None
    for i, s in enumerate(sessions):
        sd = load_session(os.path.join(sub_dir, s))
        freqs = sd['freqs']
        R = stats_session(sd, i)
        R['maps'] = {}
        for bkey, ckey in MAP_COLS:
            b = next(x for x in BANDS if x[0] == bkey)
            R['maps'][(bkey, ckey)] = chan_delta(sd, CMP[ckey], freqs, b[2], b[3])
        R['qc'] = sd['qc']
        S[s] = R
        if groups_present is None:
            ch = next(iter(sd['conds'].values()))['ch']
            groups_present = [(g, [c for c in ch if c in gset]) for _, g, gset in GROUPS]
        recs = {m['recording']: m.get('recording_file') for m in sd['meta']}
        if 'eproj' in recs:
            notes[s] = (f'EPROJ comes from a separate recording ({recs["eproj"]}) with its own '
                        f'preprocessing; EPROJ − rest crosses two recordings.')

    out, prefix = op.new_dir(sub_dir, 'gamma', sub, sessions)
    figs = []
    for maker, stem, title in (
            (lambda: fig_psd_all(S, freqs, sessions), 'G1_PSD_all_conditions',
             'G1 · Power spectra of every condition'),
            (lambda: fig_meditation(S, freqs, sessions), 'G2_PSD_meditation_vs_rest',
             'G2 · Meditation vs rest'),
            (lambda: fig_change(S, freqs, sessions), 'G3_change_in_power_spectra',
             'G3 · Change in power per frequency'),
            (lambda: fig_maps(S, sessions), 'G4_scalp_maps_gamma_change',
             'G4 · Scalp maps of the change in gamma power')):
        try:
            fig = maker()
        except Exception as e:
            print(f'[gamma] {stem}: not made ({type(e).__name__}: {e})')
            continue
        fn = f'{prefix}{stem}'
        for ext, dpi in (('png', 300), ('pdf', None)):
            fig.savefig(op.check_path(os.path.join(out, f'{fn}.{ext}')), dpi=dpi,
                        facecolor='white')
        plt.close(fig)
        figs.append((title, fn))
        print(f'[gamma] {fn}.png / .pdf')

    tables = pd.concat([S[s]['table'].assign(session=s) for s in sessions])
    tables.to_csv(op.check_path(os.path.join(out, f'{prefix}gamma_statistics.tsv')), sep='\t',
                  index=False, float_format='%.5g')
    spec_rows = []
    for s in sessions:
        for (ck, gkey), sp in S[s]['spec'].items():
            if sp is None:
                continue
            for f, m, lo, hi in zip(freqs, sp['m'], sp['lo'], sp['hi']):
                spec_rows.append(dict(session=s, condition=ck, group=gkey, freq_hz=f,
                                      log10_psd=m, ci_low=lo, ci_high=hi, n_trials=sp['n']))
    pd.DataFrame(spec_rows).to_csv(op.check_path(os.path.join(out, f'{prefix}gamma_spectra.tsv')),
                                   sep='\t', index=False, float_format='%.5g')
    map_rows = [dict(session=s, band=b, comparison=c, electrode=e, delta_db=v)
                for s in sessions for (b, c), ser in S[s]['maps'].items() if ser is not None
                for e, v in ser.items()]
    pd.DataFrame(map_rows).to_csv(op.check_path(os.path.join(out, f'{prefix}gamma_maps.tsv')),
                                  sep='\t', index=False, float_format='%.5g')
    html = write_html(out, prefix, sub, sessions, S, figs, groups_present, notes)
    op.write_about(out, 'gamma', sub, sessions, sub_dir, notes=[
        'Pipeline: gamma analysis of Biswas, Aggarwal, Sharma & Ray (2026), Imaging '
        'Neuroscience 4, doi:10.1162/IMAG.a.1145, adapted to this experiment (one '
        'participant, no eye tracker, 32 channels); details at the end of the HTML report.',
        'Trial spectra and rejection per session: <ses>\\gamma\\ (trials_*.npz, qc.tsv, '
        'electrodes_*.tsv, log.txt).',
        'Open the HTML report first.'])
    print(f'[gamma] {sub}: wrote {out}\n[gamma] open: {html}')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Gamma analysis (Biswas et al. 2026 method).')
    ap.add_argument('subjects', nargs='*')
    ap.add_argument('--ses', nargs='+', metavar='ses-NN', help='sessions (default: all analysed)')
    ap.add_argument('--redo-trials', action='store_true',
                    help='rebuild the per-session trial spectra (stage 1) on purpose')
    ap.add_argument('--boot', type=int, default=N_BOOT, help='bootstrap resamples')
    a = ap.parse_args()
    N_BOOT = a.boot
    root = cfg.RESULTS_DIR
    subs = a.subjects or sorted(d for d in os.listdir(root)
                                if re.fullmatch(r'sub-[A-Za-z0-9]+', d)
                                and os.path.isdir(os.path.join(root, d)))
    for s in subs:
        build(root, s, a.ses, redo=a.redo_trials)
