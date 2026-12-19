r"""
standard_pipeline.py — the standard pipeline (replaces the gamma pipeline as the
source of trials for every band). Computes, once per recording, everything the
analysis deck (analysis_slides.py) draws, and caches it:

    RESULTS_DIR\<sub>\<ses>\standard_pipeline\
        derived_<main|eproj>.pkl      every number the deck needs
        bad_channels_<kind>.tsv       final bad channels and WHY each is bad
        channel_tests_<kind>.tsv      every test value, per block and channel
        log.txt

    python standard_pipeline.py sub-PAC003                 every session
    python standard_pipeline.py sub-PAC003 --ses ses-02    one session
    add --redo to rebuild a session that is already done (otherwise reused)

Input = each session's preprocessed checkpoint (preprocessed_raw.fif: notch 50
and 100 Hz, 0.5-100 Hz band-pass, flat/noisy channels interpolated, average
reference, ICA + ICLabel). Preprocessing and ICA are NOT redone. Markers are
re-read from the recording with the v2 clock alignment.

Steps (each one drawn in the deck)
  1. Blocks      rest EO/EC, meditation, n-back blocks (load from the block
                 marker, modality from the stimulus tokens), EPROJ blocks.
  2. Bad channels, per block, iterated with the reference (PREP logic,
                 Bigdely-Shamlo et al. 2015, Front. Neuroinform. 9:16):
                   deviation      robust z of the channel's robust SD > 5
                                  (catches flat and very noisy channels)
                   correlation    max |r| with any other good channel < 0.4
                                  in > 1% of 1 s windows (1-40 Hz)
                   HF noise       robust z of (MAD >40 Hz / MAD <40 Hz) > 5
                   line noise     49.5-50.5 Hz power vs 44-47 + 53-56 Hz:
                                  above +3 dB, or robust z > 5 (residual mains:
                                  the notch did not work on this channel)
                   preprocessing  channels already interpolated by
                                  Preprocessing.py (variance robust z > 3 or flat)
                 Correlation also needs >= 5 such windows. A channel is bad
                 for the whole recording if it fails (any test) in blocks that
                 cover >= 25% of the tested time; failures in fewer blocks are
                 shown but left to trial rejection. Bad channels are REMOVED
                 (not interpolated): left
                 out of the reference, the spectra, the regions and the maps.
  3. Reference   robust average: mean of the GOOD channels only, recomputed
                 after each round of step 2 until no new bad channel appears.
                 Check: longitudinal bipolar pairs of neighbouring good
                 channels (reference-free).
  4. Trials      2.5 s segments of every block. A segment is rejected if any
                 good channel's peak-to-peak amplitude is > 150 µV or < 1 µV.
  5. Spectra     Welch, 1 s Hann windows, 50% overlap: 1 Hz bins, µV²/Hz.
                 1/f removed by spectral parameterisation (FOOOF/specparam,
                 Donoghue et al. 2020; 'fixed' model, 2-40 Hz).
  6. Over time   SPRiNT (Wilson et al. 2022, eLife 11:e77348): each 2.5 s
                 segment's spectrum is averaged with its 2 neighbours on each
                 side (5 x 2.5 s = 12.5 s) and parameterised, giving 1/f-free
                 spectrograms, exponent and alpha peak frequency over time.
  7. Epochs      Morlet wavelet power (2-40 Hz, cycles = max(3, f/2)), computed
                 on padded windows (1.5 s each side) and cropped:
                   working memory  -0.2 to 2.4 s around each stimulus
                   EPROJ           -10 to +10 s around each question onset;
                                   NO overlap: each trial keeps only its own
                                   fixation (from the previous trc_eprojISI)
                                   and its own question (to the next
                                   trc_eprojISI); the rest is blank (NaN).
                 Epoch rejected by the same amplitude rule as step 4.

Reads only checkpoints, qc.tsv and the recording's markers. Writes only under
RESULTS_DIR. Never touches raw data.
"""

import argparse
import datetime
import os
import pickle
import re
import sys
import warnings
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore', category=DeprecationWarning)
import config_analysis as cfg

import numpy as np
import pandas as pd

VERSION = 'standard-v1 (2026-12-17)'

# ---- step 2: bad channels (PREP defaults) ----------------------------------
DEV_Z = 5.0
CORR_MIN = 0.4
CORR_WIN_S = 1.0
CORR_BAD_FRAC = 0.01
CORR_MIN_WINDOWS = 5          # and at least this many windows (1% of a 97 s block = 1 window)
BAD_TIME_FRAC = 0.25          # removed if failing in blocks covering >= 25% of the tested
                              # time: one borderline value in one short block (12+ blocks
                              # tested) does not remove a channel, a channel bad during the
                              # whole meditation (~45% of the time) does
HF_Z = 5.0
LINE_Z = 5.0
LINE_DB_MAX = 3.0             # notched data sit far below 0 dB; a peak 3 dB above
                              # the neighbouring bins is mains the notch did not remove
FLAT_UV = 0.1                 # robust SD below this (µV) = flat
REF_ITER = 4
# ---- step 4: trials ----------------------------------------------------------
SEG_S = 2.5
P2P_MAX_UV = 150.0
P2P_MIN_UV = 1.0
# ---- step 5/6: spectra and 1/f ----------------------------------------------
WELCH_S = 1.0
FMAX = 45.0
FIT_HZ = (2.0, 40.0)
FIT_PEAK_WIDTH = (1.0, 8.0)
FIT_MAX_PEAKS = 6
FIT_MIN_R2 = 0.9              # fits below this are flagged on the slides
SPRINT_N = 5                  # segments averaged per SPRiNT time point
SPRINT_MIN_GOOD = 3           # fewer good segments in the window -> no fit
SPRINT_CONDS = ('rest_eo', 'rest_ec', 'meditation')
ALPHA_PEAK_HZ = (7.0, 13.0)
# ---- step 7: epochs ---------------------------------------------------------
WM_EPOCH = (-0.2, 2.4)
EPROJ_EPOCH = (-10.0, 10.0)
TF_FREQS = np.geomspace(2, 40, 30)
TF_PAD = 1.5
TF_DECIM = 10                 # 500 Hz -> 50 Hz time resolution of the power
EPOCH_ROIS = [('frontal', 'Frontal midline', cfg.ROIS['theta_fm']),
              ('posterior', 'Posterior', cfg.ROIS['alpha_post']),
              ('central', 'Central', cfg.ROIS['beta_fc'])]
EPROJ_GROUPS = {'self': ('past_self', 'present_self', 'future_self'),
                'nonself': ('past_nonself', 'present_nonself', 'future_nonself'),
                'other': ('space', 'judgment_moral', 'decision_moral', 'judgment_nonmoral')}
EPROJ_COND = {f'trc_eproj_{c}': g for g, cs in EPROJ_GROUPS.items() for c in cs}
EPROJ_COND['trc_eprojQuestion'] = 'other'          # task fallback for an unmapped item
EPROJ_ISI = 'trc_eprojISI'

PARAMS = {k: v for k, v in dict(globals()).items()
          if re.fullmatch(r'[A-Z][A-Z0-9_]+', k) and isinstance(v, (int, float, tuple, str))}


# ===========================================================================
# helpers
# ===========================================================================
def _robust_z(v, ref):
    r = v[ref & np.isfinite(v)]
    if r.size < 3:
        return np.zeros_like(v)
    med = np.median(r)
    mad = 1.4826 * np.median(np.abs(r - med))
    return (v - med) / mad if mad > 0 else np.zeros_like(v)


def _mad(a):
    return np.median(np.abs(a - np.median(a, axis=-1, keepdims=True)), axis=-1)


def welch(X, fs):
    """X (..., n) in µV -> freqs (<= FMAX), PSD (..., f) µV²/Hz."""
    from scipy.signal import welch as _w
    n = int(round(WELCH_S * fs))
    f, P = _w(X, fs, window='hann', nperseg=n, noverlap=n // 2, axis=-1)
    keep = f <= FMAX
    return f[keep], P[..., keep]


def fit_1f(freqs, spectrum):
    """FOOOF/specparam 'fixed' fit over FIT_HZ. Returns dict(f, periodic (log10
    above the 1/f fit), exponent, offset, r2, apf) or None if it fails."""
    from fooof import FOOOF
    if not np.all(np.isfinite(spectrum)) or np.any(spectrum <= 0):
        return None
    fm = FOOOF(peak_width_limits=FIT_PEAK_WIDTH, max_n_peaks=FIT_MAX_PEAKS,
               aperiodic_mode='fixed', verbose=False)
    try:
        fm.fit(freqs, spectrum, list(FIT_HZ))
    except Exception:
        return None
    if not fm.has_model:
        return None
    off, exp = fm.aperiodic_params_
    apf = np.nan
    pk = fm.peak_params_
    if pk is not None and len(pk):
        a = pk[(pk[:, 0] >= ALPHA_PEAK_HZ[0]) & (pk[:, 0] <= ALPHA_PEAK_HZ[1])]
        if len(a):
            apf = float(a[np.argmax(a[:, 1]), 0])
    return dict(f=fm.freqs, periodic=fm.power_spectrum - fm._ap_fit, exponent=float(exp),
                offset=float(off), r2=float(fm.r_squared_), apf=apf)


# ===========================================================================
# step 1: blocks and events
# ===========================================================================
def blocks_and_events(raw, kind):
    """Blocks [dict(cond, label, t0, t1, wm, onsets)] and EPROJ events
    [dict(t, group, label, lo, hi)], all in seconds from the first sample."""
    import Segmentation as S
    import gamma_analysis as ga
    sh = ga._ann_shift(raw)
    T = raw.times[-1]
    blocks = []
    if kind == 'main':
        for key in ('rest_eo_1', 'rest_eo_2', 'rest_ec_1', 'rest_ec_2', 'meditation'):
            on = cfg.CONDITION_MARKERS.get(key)
            pairs = S._pairs(raw, on) if on else []
            if pairs:
                t0, t1 = pairs[0]
                blocks.append(dict(cond=re.sub(r'_\d$', '', key), label=key,
                                   t0=t0 - sh, t1=min(t1 - sh, T), wm=None, onsets=[]))
        nb = []
        for load, on_name in (('0', 'trc_block0back_ON'), ('2', 'trc_block2back_ON')):
            for t0, t1 in S._pairs(raw, on_name):
                toks = S.block_tokens(raw, t0, t1)
                if not toks:
                    print(f'[standard] n-back block at {t0:.0f} s has no stimulus markers; skipped')
                    continue
                mod = Counter(m for _, m, _ in toks).most_common(1)[0][0]
                nb.append((t0, t1, ('vis' if mod == 'visual' else 'aud') + load,
                           [o - sh for o, _, _ in toks]))
        cnt = Counter()
        for t0, t1, c, ons in sorted(nb):
            cnt[c] += 1
            blocks.append(dict(cond='nb' + c[-1], label=f'{c}_{cnt[c]}', t0=t0 - sh,
                               t1=min(t1 - sh, T), wm=c, onsets=ons))
    events = []
    ann = raw.annotations
    for i, (t0, t1) in enumerate(S.eproj_windows(raw), start=1):
        a, b = t0 - sh, min(t1 - sh, T)
        blocks.append(dict(cond='eproj', label=f'eproj_{i}', t0=a, t1=b, wm=None, onsets=[]))
        q = sorted((on - sh, EPROJ_COND[d]) for on, d in zip(ann.onset, ann.description)
                   if d in EPROJ_COND and t0 < on < t1)
        isi = sorted(on - sh for on, d in zip(ann.onset, ann.description)
                     if d == EPROJ_ISI and t0 < on < t1)
        if q and not isi:
            print('[standard] EPROJ: no trc_eprojISI markers; each trial keeps only its own '
                  'question (no pre-stimulus data), so nothing overlaps')
        for k, (t, g) in enumerate(q):
            prev_q = q[k - 1][0] if k else a
            next_q = q[k + 1][0] if k + 1 < len(q) else b
            before = [s for s in isi if prev_q < s < t]          # this trial's fixation start
            after = [s for s in isi if t < s < next_q]           # end of this question
            lo = before[-1] if before else t                     # no fixation marker: no pre data
            hi = after[0] if after else next_q
            events.append(dict(t=t, group=g, label=f'eproj_{i}', lo=max(lo, t + EPROJ_EPOCH[0]),
                               hi=min(hi, t + EPROJ_EPOCH[1])))
    blocks.sort(key=lambda d: d['t0'])
    return blocks, events


# ===========================================================================
# step 2 + 3: bad channels with the robust average reference
# ===========================================================================
def block_tests(x, fs, good):
    """x (ch, n) in V, referenced to the mean of the good channels."""
    import mne
    from scipy.signal import welch as _w
    lp = mne.filter.filter_data(x, fs, 1.0, 40.0, verbose='error')
    q75, q25 = np.percentile(x, [75, 25], axis=1)
    amp = (q75 - q25) / 1.349
    dev_z = _robust_z(amp, good)
    hf_ratio = _mad(x - lp) / np.maximum(_mad(lp), 1e-20)
    hf_z = _robust_z(hf_ratio, good)
    w = int(round(CORR_WIN_S * fs))
    nw = lp.shape[1] // w
    if nw >= 1:
        W = lp[:, :nw * w].reshape(len(x), nw, w).transpose(1, 0, 2)
        W = W - W.mean(2, keepdims=True)
        sd = np.sqrt((W ** 2).sum(2))
        C = np.einsum('wcn,wdn->wcd', W, W) / np.maximum(sd[:, :, None] * sd[:, None, :], 1e-30)
        C[:, :, ~good] = 0
        idx = np.arange(len(x))
        C[:, idx, idx] = 0
        low = np.abs(C).max(2) < CORR_MIN
        corr_frac = low.mean(0)
        corr_n = low.sum(0)
    else:
        corr_frac = corr_n = np.zeros(len(x))
    f, P = _w(x, fs, nperseg=int(2 * fs), axis=-1)
    on = (f >= 49.5) & (f <= 50.5)
    nb = ((f >= 44) & (f <= 47)) | ((f >= 53) & (f <= 56))
    line_db = 10 * np.log10(np.maximum(P[:, on].mean(1), 1e-40) /
                            np.maximum(P[:, nb].mean(1), 1e-40))
    line_z = _robust_z(line_db, good)
    flags = dict(
        flat=amp * 1e6 < FLAT_UV,
        deviation=np.abs(dev_z) > DEV_Z,
        correlation=(corr_frac > CORR_BAD_FRAC) & (corr_n >= CORR_MIN_WINDOWS),
        hf_noise=hf_z > HF_Z,
        line_noise=(line_db > LINE_DB_MAX) | (line_z > LINE_Z))
    vals = dict(robust_sd_uv=amp * 1e6, deviation_z=dev_z, low_corr_fraction=corr_frac,
                hf_noise_z=hf_z, line_noise_db=line_db, line_noise_z=line_z)
    return vals, flags


WHY = {'flat': lambda v: f'flat (robust SD {v["robust_sd_uv"]:.2f} µV)',
       'deviation': lambda v: f'deviation z = {v["deviation_z"]:.1f}',
       'correlation': lambda v: f'low correlation in {100 * v["low_corr_fraction"]:.1f}% of 1 s windows',
       'hf_noise': lambda v: f'high-frequency noise z = {v["hf_noise_z"]:.1f}',
       'line_noise': lambda v: f'50 Hz residual {v["line_noise_db"]:+.1f} dB (z = {v["line_noise_z"]:.1f})'}


def find_bad_channels(data, fs, ch, blocks, pre_bads, say):
    """Iterate: tests per block on the robust-average-referenced data -> new bad
    channels -> new reference ... until stable. Returns (bad set, reasons
    {ch: [str]}, rows of the last round, rounds)."""
    bad = {c for c in pre_bads if c in ch}
    reasons = {c: ['interpolated in preprocessing (variance robust z > 3 or flat)'] for c in bad}
    rows = []
    for it in range(1, REF_ITER + 1):
        good = np.array([c not in bad for c in ch])
        rows, fails, fail_s, total = [], {}, Counter(), 0.0
        for b in blocks:
            s0, s1 = int(round(b['t0'] * fs)), int(round(b['t1'] * fs))
            if s1 - s0 < 2 * fs:
                continue
            total += (s1 - s0) / fs
            x = data[:, s0:s1]
            x = x - x[good].mean(0)
            vals, flags = block_tests(x, fs, good)
            for j, c in enumerate(ch):
                failed = [k for k, m in flags.items() if m[j]]
                rows.append(dict(block=b['label'], condition=b['cond'], channel=c,
                                 seconds=round((s1 - s0) / fs, 1),
                                 **{k: round(float(v[j]), 4) for k, v in vals.items()},
                                 failed=' '.join(failed), round=it))
                if failed and c not in bad:
                    v = {k: vv[j] for k, vv in vals.items()}
                    fail_s[c] += (s1 - s0) / fs
                    fails.setdefault(c, []).extend(f'{b["label"]}: {WHY[k](v)}' for k in failed)
        new = {c: [f'fails in {100 * fail_s[c] / total:.0f}% of the tested time'] + r
               for c, r in fails.items() if total and fail_s[c] / total >= BAD_TIME_FRAC}
        if not new:
            say(f'bad channels: round {it}: no new bad channel; stable')
            break
        say(f'bad channels: round {it}: new {sorted(new)}')
        for c, r in new.items():
            reasons[c] = reasons.get(c, []) + r
        bad |= set(new)
        if len(ch) - len(bad) < 3:
            raise SystemExit(f'Fewer than 3 good channels left after round {it} '
                             f'({sorted(bad)}). The thresholds do not suit this recording; '
                             'nothing was written. Check channel_tests in the log.')
    if len(bad) > 0.25 * len(ch):
        say(f'WARNING: {len(bad)} of {len(ch)} channels are bad; check the QC slides')
    return bad, reasons, rows, it


def bipolar_pairs(ch, good):
    """Longitudinal neighbours (front -> back) among good channels."""
    from prelim_slides import grid_pos
    g = grid_pos([c for c, ok in zip(ch, good) if ok])
    pairs = []
    for a, (xa, ra) in g.items():
        for dr in (1, 2):
            cand = [(abs(xb - xa), b) for b, (xb, rb) in g.items() if rb == ra + dr
                    and abs(xb - xa) <= 0.5]
            if cand:
                b = min(cand)[1]
                pairs.append((a, b, ((xa + g[b][0]) / 2, (ra + g[b][1]) / 2)))
                break
    return pairs


# ===========================================================================
# steps 4-7
# ===========================================================================
def segment_spectra(data, fs, ch, good, blocks, pairs, say):
    """Per condition: robust-reference segment PSDs, rejection, and the
    condition means under the old (checkpoint) reference and bipolar."""
    gi = np.flatnonzero(good)
    pi = [(ch.index(a), ch.index(b)) for a, b, _ in pairs]
    n = int(round(SEG_S * fs))
    out, old, bip, freqs = {}, {}, {}, None
    for b in blocks:
        s0, s1 = int(round(b['t0'] * fs)), int(round(b['t1'] * fs))
        k = (s1 - s0) // n
        if k < 1:
            continue
        X = data[:, s0:s0 + k * n].reshape(len(ch), k, n).transpose(1, 0, 2) * 1e6   # µV, old ref
        Xr = X - X[:, gi].mean(1, keepdims=True)                                     # robust ref
        p2p = np.ptp(Xr[:, gi], axis=2)
        why = np.where(p2p.max(1) > P2P_MAX_UV, 1, np.where(p2p.min(1) < P2P_MIN_UV, 2, 0))
        freqs, P = welch(Xr, fs)
        _, Po = welch(X, fs)
        Xb = np.stack([X[:, i] - X[:, j] for i, j in pi], 1) if pi else None
        Pb = welch(Xb, fs)[1] if Xb is not None else None
        d = out.setdefault(b['cond'], dict(psd=[], t=[], block=[], why=[], abs_t=[]))
        d['psd'].append(P.astype(np.float32))
        d['t'].append(np.arange(k) * SEG_S)
        d['abs_t'].append(b['t0'] + np.arange(k) * SEG_S)
        d['block'].append(np.array([b['label']] * k))
        d['why'].append(why.astype(np.int8))
        ok = why == 0
        o = old.setdefault(b['cond'], [0, 0])
        o[0] = o[0] + Po[ok].sum(0)
        o[1] += int(ok.sum())
        if Pb is not None:
            bb = bip.setdefault(b['cond'], [0, 0])
            bb[0] = bb[0] + Pb[ok].sum(0)
            bb[1] += int(ok.sum())
    for c, d in out.items():
        for k in list(d):
            d[k] = np.concatenate(d[k])
        d['good'] = d['why'] == 0
        say(f'  {c:10s} {len(d["good"]):4d} segments: rejected {int((~d["good"]).sum()):3d} '
            f'(> {P2P_MAX_UV:g} µV: {int((d["why"] == 1).sum())}, '
            f'< {P2P_MIN_UV:g} µV: {int((d["why"] == 2).sum())})')
    old = {c: (v[0] / v[1] if v[1] else None) for c, v in old.items()}
    bip = {c: (v[0] / v[1] if v[1] else None) for c, v in bip.items()}
    return freqs, out, old, bip


def condition_fits(freqs, seg, good):
    """FOOOF on each condition's mean spectrum, per good channel."""
    res = {}
    for c, d in seg.items():
        if not d['good'].any():
            continue
        m = d['psd'][d['good']].astype(float).mean(0)
        res[c] = [fit_1f(freqs, m[j]) if good[j] else None for j in range(m.shape[0])]
    return res


def sprint(freqs, seg, good, say):
    """SPRiNT: per segment, mean of the SPRINT_N neighbouring good segments of
    the same block, parameterised per good channel."""
    out = {}
    h = SPRINT_N // 2
    for c in SPRINT_CONDS:
        d = seg.get(c)
        if d is None:
            continue
        n, nch = len(d['t']), d['psd'].shape[1]
        fk = None
        per = exp = off = r2 = apf = None
        say(f'  SPRiNT {c}: {n} time points x {int(good.sum())} channels ...')
        for i in range(n):
            same = np.flatnonzero((d['block'] == d['block'][i]) &
                                  (np.abs(np.arange(n) - i) <= h) & d['good'])
            if len(same) < SPRINT_MIN_GOOD:
                continue
            m = d['psd'][same].astype(float).mean(0)
            for j in range(nch):
                if not good[j]:
                    continue
                r = fit_1f(freqs, m[j])
                if r is None:
                    continue
                if fk is None:
                    fk = r['f']
                    per = np.full((n, nch, len(fk)), np.nan, np.float32)
                    exp, off, r2, apf = (np.full((n, nch), np.nan, np.float32) for _ in range(4))
                per[i, j] = r['periodic']
                exp[i, j], off[i, j], r2[i, j], apf[i, j] = r['exponent'], r['offset'], r['r2'], r['apf']
        if fk is not None:
            out[c] = dict(f=fk, periodic=per, exponent=exp, offset=off, r2=r2, apf=apf)
    return out


def epochs_tfr(data, fs, ch, good, blocks, events, say):
    """Morlet power per epoch, averaged over each ROI's good channels."""
    from mne.time_frequency import tfr_array_morlet
    gi = np.flatnonzero(good)
    rois = [(k, [ch.index(c) for c in chans if c in ch and good[ch.index(c)]])
            for k, _, chans in EPOCH_ROIS]
    use = sorted({j for _, js in rois for j in js})
    if not use:
        return {}
    ncyc = np.maximum(3.0, TF_FREQS / 2.0)
    pad = int(round(TF_PAD * fs))

    def run(onsets, win, bounds=None):
        a0, a1 = int(round(win[0] * fs)), int(round(win[1] * fs))
        segs, keep, okb = [], [], []
        for i, t in enumerate(onsets):
            s = int(round(t * fs))
            lo, hi = s + a0 - pad, s + a1 + pad
            if lo < 0 or hi > data.shape[1]:
                continue
            x = data[:, lo:hi] * 1e6
            x = x - x[gi].mean(0)
            v0, v1 = pad, x.shape[1] - pad
            if bounds is not None:
                v0 = max(v0, pad + int(round((bounds[i][0] - t - win[0]) * fs)))
                v1 = min(v1, pad + int(round((bounds[i][1] - t - win[0]) * fs)))
            p2p = np.ptp(x[gi, v0:v1], axis=1) if v1 - v0 > 1 else np.zeros(len(gi))
            okb.append(bool(v1 - v0 > 1 and p2p.max() <= P2P_MAX_UV and p2p.min() >= P2P_MIN_UV))
            segs.append(x[use])
            keep.append(i)
        if not segs:
            return None
        P = tfr_array_morlet(np.stack(segs), fs, TF_FREQS, n_cycles=ncyc, output='power',
                             decim=TF_DECIM, verbose=False)              # (n, ch, f, t)
        tt = (np.arange(P.shape[-1]) * TF_DECIM - pad) / fs + win[0]
        crop = (tt >= win[0] - 1e-9) & (tt <= win[1] + 1e-9)
        P, tt = P[..., crop], tt[crop]
        R = np.stack([P[:, [use.index(j) for j in js]].mean(1) if js else
                      np.full(P[:, 0].shape, np.nan) for _, js in rois], 1).astype(np.float32)
        if bounds is not None:
            for r, i in enumerate(keep):
                rel_lo, rel_hi = bounds[i][0] - onsets[i], bounds[i][1] - onsets[i]
                R[r][..., (tt < rel_lo) | (tt > rel_hi)] = np.nan
        return dict(power=R, times=tt, good=np.array(okb), idx=np.array(keep))

    out = {}
    for b in blocks:
        if b['wm'] and b['onsets']:
            r = run(b['onsets'], WM_EPOCH)
            if r is None:
                continue
            ons = np.array(b['onsets'])
            r['soa'] = float(np.median(np.diff(ons))) if len(ons) > 1 else np.nan
            d = out.setdefault(b['wm'], [])
            d.append(r)
    for k, lst in list(out.items()):
        out[k] = dict(power=np.concatenate([r['power'] for r in lst]), times=lst[0]['times'],
                      good=np.concatenate([r['good'] for r in lst]),
                      soa=float(np.nanmedian([r['soa'] for r in lst])))
    if events:
        ons = [e['t'] for e in events]
        r = run(ons, EPROJ_EPOCH, bounds=[(e['lo'], e['hi']) for e in events])
        if r is not None:
            r['group'] = np.array([events[i]['group'] for i in r['idx']])
            r['span'] = np.array([(events[i]['lo'] - events[i]['t'], events[i]['hi'] - events[i]['t'])
                                  for i in r['idx']])
            out['eproj'] = r
    for k, v in out.items():
        say(f'  epochs {k:6s}: {len(v["good"])} (rejected {int((~v["good"]).sum())})')
    return out


# ===========================================================================
# driver
# ===========================================================================
def _pre_bads(ses_dir, kind):
    p = os.path.join(ses_dir, 'qc.tsv' if kind == 'main' else os.path.join('eproj', 'qc.tsv'))
    out = dict(bads=[], ica={})
    if not os.path.exists(p):
        return out
    q = pd.read_csv(p, sep='\t', dtype=str)
    for _, r in q.iterrows():
        if r['check'] == 'bad_channels' and r['value'] not in ('none', 'nan', None):
            out['bads'] = [c.strip() for c in str(r['value']).split(',') if c.strip()]
        elif str(r['check']).startswith('ica_removed'):
            out['ica'][r['check']] = r['value']
    return out


MATCH_S = 2.0        # a recording found by name must be this close in length to the checkpoint


def fix_markers(raw, logp, sub, ses, kind, say):
    """Re-read the markers with the v2 clock alignment from the recording named
    in log.txt. If that file was renamed, use the only recording of this kind
    (main / EPROJ) in the session's eeg folder, but only if its EEG length
    matches the checkpoint (same recording); otherwise stop this session."""
    import mne
    import pyxdf
    import FileLoading as FL
    import gamma_analysis as ga
    name = ga._recording_name(logp)
    eeg_dir = os.path.join(cfg.DATA_DIR, sub, ses, 'eeg')
    path = os.path.join(eeg_dir, name) if name else None
    if not path or not os.path.exists(path):
        cands = sorted(f for f in (os.listdir(eeg_dir) if os.path.isdir(eeg_dir) else [])
                       if f.lower().endswith('.xdf') and ('eproj' in f.lower()) == (kind == 'eproj'))
        if len(cands) != 1:
            raise SystemExit(
                f'{ses} {kind}: the recording named in {logp} ({name}) is not in {eeg_dir}, and '
                f'{"no" if not cands else len(cands)} other {kind} .xdf file(s) are there'
                f'{": " + ", ".join(cands) if cands else ""}. Put the right file name on the '
                f'"file:" line of {logp} and run again.')
        say(f'markers: {name} not found; trying the only {kind} recording there: {cands[0]}')
        path = os.path.join(eeg_dir, cands[0])
    streams, _ = pyxdf.load_xdf(path)
    eeg, mrk = FL._pick_streams(streams)
    fs = float(eeg['info']['nominal_srate'][0]) or cfg.SFREQ
    rec_s = len(eeg['time_stamps']) / fs
    if abs(rec_s - raw.n_times / raw.info['sfreq']) > MATCH_S:
        raise SystemExit(f'{ses} {kind}: {os.path.basename(path)} lasts {rec_s:.1f} s but the '
                         f'checkpoint {raw.n_times / raw.info["sfreq"]:.1f} s: not the recording '
                         f'that was preprocessed. Put the right file name in {logp}.')
    onsets, note = FL.marker_onsets(eeg['time_stamps'], mrk['time_stamps'], fs)
    desc = [x[0] for x in mrk['time_series']]
    keep = (onsets >= 0) & (onsets <= raw.times[-1])
    raw.set_annotations(mne.Annotations(onset=onsets[keep], duration=np.zeros(int(keep.sum())),
                                        description=[d for d, k in zip(desc, keep) if k]))
    say(f'markers: re-read from {os.path.basename(path)} (length matches the checkpoint '
        f'within {MATCH_S:g} s): {note}')


def process_recording(sub_dir, sub, ses, kind, fif, logp, say):
    import mne
    raw = mne.io.read_raw_fif(fif, preload=True, verbose='error')
    fix_markers(raw, logp, sub, ses, kind, say)
    blocks, events = blocks_and_events(raw, kind)
    if not blocks:
        say(f'{kind}: no analysable blocks; nothing written')
        return None
    say(f'{kind}: blocks: ' + ', '.join(f'{b["label"]} {b["t1"] - b["t0"]:.0f} s' for b in blocks))
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    ch = [raw.ch_names[p] for p in picks]
    fs = raw.info['sfreq']
    info = mne.pick_info(raw.info, picks)
    data = raw.get_data(picks=picks)            # V, checkpoint (average) reference
    dur = raw.times[-1]
    del raw
    pre = _pre_bads(os.path.join(sub_dir, ses), kind)
    bad, reasons, rows, rounds = find_bad_channels(data, fs, ch, blocks, pre['bads'], say)
    good = np.array([c not in bad for c in ch])
    say(f'{kind}: bad channels (removed): {sorted(bad) or "none"}')
    for c in sorted(bad):
        say(f'  {c}: ' + '; '.join(reasons[c]))
    pairs = bipolar_pairs(ch, good)
    say(f'{kind}: {len(pairs)} bipolar pairs')
    freqs, seg, old, bip = segment_spectra(data, fs, ch, good, blocks, pairs, say)
    fits = condition_fits(freqs, seg, good)
    sp = sprint(freqs, seg, good, say)
    ep = epochs_tfr(data, fs, ch, good, blocks, events, say)
    return dict(version=VERSION, params=PARAMS, sub=sub, ses=ses, kind=kind, made=f'{datetime.datetime.now():%Y-%m-%d %H:%M}',
                ch=ch, good=good, bads=sorted(bad), reasons=reasons, pre_bads=pre['bads'],
                ica=pre['ica'], tests=rows, rounds=rounds, info=info, duration=dur,
                blocks=[{k: v for k, v in b.items() if k != 'onsets'} for b in blocks],
                n_events=len(events), freqs=freqs, seg=seg, old_ref=old, bipolar=bip,
                pairs=pairs, fits=fits, sprint=sp, epochs=ep)


def run_session(sub_dir, sub, ses, redo=False):
    import gamma_analysis as ga
    ses_dir = os.path.join(sub_dir, ses)
    odir = os.path.join(ses_dir, 'standard_pipeline')
    recs = ga._recordings(ses_dir)
    if not recs:
        print(f'[standard] {sub} {ses}: no preprocessed checkpoint; run run_analysis.py first.')
        return []
    os.makedirs(odir, exist_ok=True)
    done = []
    with open(os.path.join(odir, 'log.txt'), 'a', encoding='utf-8') as log:
        def say(msg):
            print(f'[standard] {msg}')
            log.write(msg + '\n')
            log.flush()
        for kind, fif, logp in recs:
            pk = os.path.join(odir, f'derived_{kind}.pkl')
            if os.path.exists(pk) and not redo:
                with open(pk, 'rb') as f:
                    v = pickle.load(f).get('version')
                if v == VERSION:
                    print(f'[standard] {sub} {ses} {kind}: already computed ({pk}); reused.')
                    done.append(pk)
                    continue
                say(f'{kind}: cache is from {v}, not {VERSION}; recomputing')
            say(f'=== {sub} {ses} {kind}: {datetime.datetime.now():%Y-%m-%d %H:%M} ({VERSION}) ===')
            try:
                d = process_recording(sub_dir, sub, ses, kind, fif, logp, say)
            except SystemExit as e:
                say(f'SKIPPED {sub} {ses} {kind}: {e}')
                continue
            if d is None:
                continue
            with open(pk, 'wb') as f:
                pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
            pd.DataFrame([dict(channel=c, removed=c in d['bads'],
                               why='; '.join(d['reasons'].get(c, [])))
                          for c in d['ch']]).to_csv(
                os.path.join(odir, f'bad_channels_{kind}.tsv'), sep='\t', index=False)
            pd.DataFrame(d['tests']).to_csv(os.path.join(odir, f'channel_tests_{kind}.tsv'),
                                            sep='\t', index=False)
            say(f'{kind}: wrote {pk}')
            done.append(pk)
    return done


def load_session(ses_dir):
    """{kind: derived dict} for one session, or {}."""
    odir = os.path.join(ses_dir, 'standard_pipeline')
    out = {}
    for kind in ('main', 'eproj'):
        p = os.path.join(odir, f'derived_{kind}.pkl')
        if os.path.exists(p):
            with open(p, 'rb') as f:
                d = pickle.load(f)
            if d.get('version') == VERSION:
                out[kind] = d
    return out


def main():
    import gamma_analysis as ga
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('subjects', nargs='+')
    ap.add_argument('--ses', nargs='+')
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args()
    for sub in a.subjects:
        sub_dir = os.path.join(cfg.RESULTS_DIR, sub)
        for ses in ga._sessions(sub_dir):
            if a.ses and ses not in a.ses:
                continue
            run_session(sub_dir, sub, ses, a.redo)


if __name__ == '__main__':
    main()
