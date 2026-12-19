r"""
analysis_slides.py — the analysis deck of the standard pipeline: one PowerPoint
with a visual for every pipeline step, every participant and session.

    python analysis_slides.py sub-PAC002 sub-PAC003          one deck, in this order
    python analysis_slides.py sub-PAC003 --ses ses-01 ses-02
    python analysis_slides.py sub-PAC003 --channels Fz C3 O1 spectra/spectrogram
                                                             slides for these only

Numbers come from standard_pipeline.py (computed once per recording and cached
in <ses>\standard_pipeline\; run here automatically where missing).

Slides
  Pipeline      flowchart; bad-channel criteria
  per participant
    Step 1  blocks          when each block was recorded, per session
    Step 2  bad channels    per session: every test x block (which test failed
                            where), test values per channel with thresholds;
                            then all sessions compared (why one is noisier)
    Step 3  reference       old average vs robust average (rest EC); bipolar
    Step 4  trials          segments and epochs kept / rejected
    Step 5  spectra         head-layout overview, raw and 1/f removed; 1/f
                            exponent per channel and condition; one slide per
                            channel (raw above, 1/f removed below)
    Step 6  spectrograms    per channel, raw and 1/f removed (SPRiNT), with
                            delta / alpha / beta lines under each
    Step 7  epochs          working memory (-0.2 to 2.4 s) and EPROJ (-10 to
                            +10 s, no overlap): time-frequency per region and
                            band-power lines averaged over epochs (95% CI)
    Step 8  meditation alpha  alpha over time vs rest EC / EO, where it first
                            stays below rest EC, alpha maps every 2 min,
                            alpha peak frequency and theta/alpha over time

ALL axes are fixed (SCALES below): the same x and y limits on every slide,
session and participant. Values outside are clipped and listed when the deck is
made, so a limit can be widened here.
"""

import argparse
import datetime
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyBboxPatch

import config_analysis as cfg
import gamma_analysis as ga          # session listing only
import output_paths as op
import prelim_slides as ps           # head layout from 10-20 names
import standard_pipeline as sp

# EPROJ epochs are blank (NaN) outside each trial on purpose
warnings.filterwarnings('ignore', message='Mean of empty slice')
warnings.filterwarnings('ignore', message='All-NaN slice')

# ---------------------------------------------------------------------------
# FIXED SCALES -- every slide uses these; change here only
# ---------------------------------------------------------------------------
SCALES = dict(
    psd_hz=(1, 45),                 # spectra x (log axis)
    psd_db=(-30, 20),               # raw spectra y, dB re 1 µV²/Hz
    periodic_db=(-2, 12),           # 1/f removed, dB above the 1/f fit
    spec_hz=(1, 45),                # spectrogram y
    spec_db=(-25, 10),              # raw spectrogram colour
    spec_periodic_db=(0, 10),       # SPRiNT spectrogram colour
    band_db=(-25, 15),              # raw band power lines under spectrograms
    band_periodic_db=(-2, 12),      # 1/f-removed band lines
    exponent=(0.5, 2.5),            # 1/f exponent colour
    tf_hz=(2, 40),                  # time-frequency y (log)
    tf_change_db=(-3, 3),           # time-frequency colour, dB vs baseline
    epoch_band_db=(-4, 4),          # epoch band lines, dB vs baseline
    alpha_map_db=(-6, 6),           # meditation alpha maps, dB vs rest EC
    apf_hz=(7, 13),                 # alpha peak frequency
    theta_alpha_db=(-15, 10),       # theta minus alpha, dB
    qc_dev_z=(0, 15), qc_corr_pct=(0, 20), qc_hf_z=(0, 15), qc_line_db=(-30, 10),
)
WM_BASE = (-0.2, 0.0)
EPROJ_BASE = (-3.0, -0.5)
BANDS = [('delta', 'Delta 1–4 Hz', 1, 4, '#56B4E9'),
         ('alpha', 'Alpha 8–13 Hz', 8, 13, '#CC79A7'),
         ('beta', 'Beta 13–30 Hz', 13, 30, '#E69F00')]
CONDS = [('rest_eo', 'Rest EO', '#009E73', (0, (4, 2))),
         ('rest_ec', 'Rest EC', '#0072B2', '-'),
         ('meditation', 'Meditation', '#CC79A7', '-'),
         ('nb0', 'WM 0-back', '#E69F00', '-'),
         ('nb2', 'WM 2-back', '#D55E00', '-'),
         ('eproj', 'EPROJ', '#6A3D9A', '-')]
SPEC_CONDS = ['rest_eo', 'rest_ec', 'meditation']
WM_CONDS = [('vis0', 'Visual 0-back', '#F0B54A'), ('vis2', 'Visual 2-back', '#D55E00'),
            ('aud0', 'Auditory 0-back', '#7FB8E0'), ('aud2', 'Auditory 2-back', '#0072B2')]
EPROJ_GROUPS = [('self', 'Self (past / present / future)', '#CC79A7'),
                ('nonself', 'Non-self', '#009E73'),
                ('other', 'Space / moral', '#6B7280')]
REF_COND = 'rest_ec'
ALPHA_ROI = 'alpha_post'
SMOOTH = sp.SPRINT_N                 # raw lines use the same 5-segment window as SPRiNT
STAY_BELOW_S = 60                    # meditation: alpha below rest EC for at least this long
MAP_WIN_MIN = 2.0                    # minutes per meditation alpha map
N_BOOT = 500
SEED = 0
DPI = 150
SLIDE_W, SLIDE_H = 13.333, 7.5
INK, MUTED, BAD = '#1F2937', '#6B7280', '#DC2626'
RC = {'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.edgecolor': '#9CA3AF',
      'axes.linewidth': 0.8, 'xtick.color': MUTED, 'ytick.color': MUTED,
      'axes.labelcolor': INK, 'axes.titlecolor': INK}
CLIPPED = {}                         # scale name -> [min, max] seen outside the limits


def _check(name, v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return
    lo, hi = SCALES[name]
    if (v < lo).mean() > 0.01 or (v > hi).mean() > 0.01:
        c = CLIPPED.setdefault(name, [np.inf, -np.inf])
        c[0], c[1] = min(c[0], np.percentile(v, 1)), max(c[1], np.percentile(v, 99))


# ---------------------------------------------------------------------------
# data access
# ---------------------------------------------------------------------------
def _src(S, cond):
    """The derived dict that holds a condition (EPROJ may be its own recording)."""
    if cond == 'eproj' and 'eproj' in S and 'eproj' in S['eproj']['seg']:
        return S['eproj']
    m = S.get('main')
    if m is not None and cond in m['seg']:
        return m
    return None


def _ok(d, n):
    return d is not None and n in d['ch'] and d['good'][d['ch'].index(n)]


def _seg_ids(d):
    _, ids = np.unique(d['block'], return_inverse=True)
    return ids


def cond_spectrum(S, cond, rng):
    """dB mean and 95% moving-block bootstrap band, (ch, f), robust reference."""
    src = _src(S, cond)
    if src is None:
        return None
    d = src['seg'][cond]
    X = d['psd'][d['good']].astype(float)
    if not len(X):
        return None
    m = X.mean(0)
    out = dict(src=src, n=len(X), total=len(d['good']), m=10 * np.log10(m), lo=None, hi=None)
    if len(X) >= 4:
        W = ga.boot_weights(_seg_ids(d)[d['good']], rng, n_boot=N_BOOT)
        B = np.einsum('bn,ncf->bcf', W, X)
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        out.update(lo=10 * np.log10(lo), hi=10 * np.log10(hi))
    bad = ~src['good']
    for k in ('m', 'lo', 'hi'):
        if out[k] is not None:
            out[k][bad] = np.nan
    return out


def periodic_of(S, cond, n):
    src = _src(S, cond)
    if not _ok(src, n) or cond not in src['fits']:
        return None
    return src['fits'][cond][src['ch'].index(n)]


def band_mask(f, lo, hi):
    return (f >= lo) & (f <= hi)


# ---------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------
def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)


def _title(fig, text):
    import textwrap
    fig.suptitle('\n'.join(textwrap.wrap(text, 105)), x=0.012, ha='left', fontsize=15,
                 fontweight='bold', color=INK)


def _logx(ax, lo, hi, labels=True, ticks=(1, 2, 4, 8, 13, 20, 30, 40, 45)):
    ax.set_xscale('log')
    ax.set_xlim(lo, hi)
    t = [x for x in ticks if lo <= x <= hi]
    ax.set_xticks(t)
    ax.set_xticklabels([str(x) for x in t] if labels else [])
    ax.minorticks_off()


def _empty(ax, text, color=MUTED):
    ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes, color=color,
            fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#E5E7EB')


def _cond(key):
    return next(c for c in CONDS if c[0] == key)


def _legend(fig, keys, loc='outside lower center'):
    keys = [k for k in keys]
    if not keys:
        return
    fig.legend([Line2D([], [], color=_cond(k)[2], ls=_cond(k)[3], lw=2.4) for k in keys],
               [_cond(k)[1] for k in keys], loc=loc, ncol=len(keys), frameon=False, fontsize=12)


def head_layout(fig, pos, draw, label, key=None):
    """pos {name: (x, row)}; draw(ax, name); label(name) -> (text, colour)."""
    rows = sorted({r for _, r in pos.values()})
    rix = {r: i for i, r in enumerate(rows)}
    umax = max([abs(x) for x, _ in pos.values()] + [1])
    top, bottom = 0.90, 0.025
    pitch = (top - bottom) / max(len(rows), 1)
    h = 0.80 * pitch
    unit = min(0.092, 0.77 / (2 * (umax + 0.42)))
    w = 0.84 * unit
    cx = 0.395
    bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bg.axis('off')
    bg.add_patch(Ellipse((cx, (top + bottom) / 2), 2 * (umax + 0.5) * unit, top - bottom + 0.03,
                         fill=False, color='#E5E7EB', lw=1.2))
    for n, (x, r) in pos.items():
        y0 = top - (rix[r] + 1) * pitch + (pitch - h) / 2
        ax = fig.add_axes([cx + x * unit - w / 2, y0, w, h])
        ax.patch.set_alpha(0)
        draw(ax, n)
        ax.set_yticklabels([])
        ax.tick_params(length=1.5)
        t, c = label(n)
        ax.text(0.98, 0.96, t, transform=ax.transAxes, ha='right', va='top', fontsize=9,
                fontweight='bold', color=c)
        _style(ax)
    if key:
        k = fig.add_axes([0.855, 0.10, 0.13, 0.30])
        key(k)
        _style(k)


# ---------------------------------------------------------------------------
# pipeline slides
# ---------------------------------------------------------------------------
STEPS = [
    ('1  Preprocessing (once)', 'Notch 50 + 100 Hz · band-pass 0.5–100 Hz · flat / noisy channels · '
                                'ICA + ICLabel (muscle, eye, heart, line, channel noise removed)'),
    ('2  Bad channels', 'Per block: deviation, correlation, high-frequency noise, 50 Hz residual, '
                        'flat · iterated with the reference · removed, reasons listed'),
    ('3  Reference', 'Robust average: mean of the good channels only · check: bipolar pairs'),
    ('4  Trials', f'{sp.SEG_S:g} s segments · rejected if any good channel > {sp.P2P_MAX_UV:g} µV '
                  f'or < {sp.P2P_MIN_UV:g} µV peak-to-peak'),
    ('5  Spectra', 'Welch 1 s, 1 Hz bins · 1/f removed by spectral parameterisation (2–40 Hz)'),
    ('6  Over time', f'SPRiNT: {sp.SPRINT_N} neighbouring segments per fit · 1/f-free spectrograms, '
                     'band lines, alpha peak frequency'),
    ('7  Epochs', 'Morlet 2–40 Hz · WM −0.2 to 2.4 s · EPROJ −10 to +10 s with no overlap '
                  'between trials · band lines averaged over epochs'),
    ('8  Meditation alpha', 'Alpha vs rest EC / EO over time · when it stays below rest EC · '
                            'maps every 2 min · alpha peak frequency, theta/alpha'),
]


def fig_flowchart():
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
        _title(fig, 'Standard pipeline: one set of trials and channels for every band')
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.86])
        ax.axis('off')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, len(STEPS))
        for i, (head, body) in enumerate(STEPS):
            y = len(STEPS) - i - 0.5
            ax.add_patch(FancyBboxPatch((0.01, y - 0.36), 0.24, 0.72, boxstyle='round,pad=0.01',
                                        fc='#EEF2FF', ec='#6366F1', lw=1.2))
            ax.text(0.02, y, head, va='center', fontsize=14, fontweight='bold', color=INK)
            ax.text(0.27, y, body, va='center', fontsize=12, color=INK, wrap=True)
            if i < len(STEPS) - 1:
                ax.annotate('', xy=(0.13, y - 0.62), xytext=(0.13, y - 0.38),
                            arrowprops=dict(arrowstyle='->', color='#6366F1', lw=1.4))
    return fig


def fig_criteria():
    rows = [('Test', 'Bad if', 'Catches'),
            ('Flat', f'robust SD < {sp.FLAT_UV:g} µV', 'disconnected electrode'),
            ('Deviation', f'|robust z| of robust SD > {sp.DEV_Z:g}', 'very noisy or very quiet channel'),
            ('Correlation', f'max |r| with any good channel < {sp.CORR_MIN:g} in > '
                            f'{100 * sp.CORR_BAD_FRAC:g}% (and ≥ {sp.CORR_MIN_WINDOWS}) of '
                            f'{sp.CORR_WIN_S:g} s windows (1–40 Hz)',
             'channel not following the brain signal'),
            ('High-frequency noise', f'robust z of MAD(>40 Hz)/MAD(<40 Hz) > {sp.HF_Z:g}', 'muscle, poor contact'),
            ('50 Hz residual', f'49.5–50.5 Hz vs 44–47 + 53–56 Hz > {sp.LINE_DB_MAX:g} dB, '
                               f'or robust z > {sp.LINE_Z:g}', 'notch not enough (e.g. FC1)'),
            ('Preprocessing', 'already interpolated by Preprocessing.py (variance robust z > 3 or flat)',
             'channels bad over the whole recording')]
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
        _title(fig, 'Step 2 · how a channel is judged bad')
        ax = fig.add_axes([0.02, 0.17, 0.96, 0.72])
        ax.axis('off')
        t = ax.table(cellText=[r for r in rows[1:]], colLabels=rows[0], loc='upper center',
                     cellLoc='left', colWidths=[0.17, 0.53, 0.30])
        t.auto_set_font_size(False)
        t.set_fontsize(12)
        t.scale(1, 2.4)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor('#D1D5DB')
            if r == 0 or c == 0:
                cell.set_text_props(fontweight='bold')
        fig.text(0.02, 0.05,
                 'Each test runs on every block (rest, meditation, every n-back block, EPROJ), on data '
                 'referenced to the mean of the good channels; new bad channels change the reference, so '
                 f'the tests repeat (up to {sp.REF_ITER} rounds) until no new channel fails. A channel '
                 f'failing in blocks that cover ≥ {100 * sp.BAD_TIME_FRAC:.0f}% of the tested time is '
                 'removed for the whole recording (not interpolated); failures in fewer blocks are shown on '
                 'the next slides and left to trial rejection. Thresholds: PREP pipeline, Bigdely-Shamlo et '
                 'al. 2015.', fontsize=11.5, color=MUTED, wrap=True)
    return fig


# ---------------------------------------------------------------------------
# step 1: blocks
# ---------------------------------------------------------------------------
def fig_timeline(sub, D, sessions):
    tmax = max(S[k]['duration'] for S in D.values() for k in S) / 60
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(sessions), 1, figsize=(SLIDE_W, SLIDE_H), squeeze=False,
                                 layout='constrained', sharex=True)
        _title(fig, f'{sub} · step 1 · blocks found in each recording (minutes from recording start)')
        for ax, s in zip(axes[:, 0], sessions):
            for y, kind in enumerate(('main', 'eproj')):
                d = D[s].get(kind)
                if d is None:
                    continue
                for b in d['blocks']:
                    col = _cond(b['cond'])[2]
                    ax.barh(y, (b['t1'] - b['t0']) / 60, left=b['t0'] / 60, color=col, height=0.6)
                    ax.text((b['t0'] + b['t1']) / 120, y + 0.42, b['label'], ha='center', fontsize=7.5,
                            color=MUTED, rotation=0)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(['main file', 'EPROJ file'])
            ax.set_ylim(-0.6, 1.8)
            ax.set_xlim(0, tmax)
            ax.set_title(s, loc='left', fontsize=13, fontweight='bold')
            _style(ax)
        axes[-1, 0].set_xlabel('minutes')
        _legend(fig, [c[0] for c in CONDS])
    return fig


# ---------------------------------------------------------------------------
# step 2: bad channels
# ---------------------------------------------------------------------------
LETTER = {'flat': 'F', 'deviation': 'D', 'correlation': 'C', 'hf_noise': 'H', 'line_noise': 'L'}


def fig_qc_grid(sub, s, d):
    ch = ps.channel_order(d['ch'])
    blocks = [b['label'] for b in d['blocks']]
    tests = {(r['block'], r['channel']): r['failed'] for r in d['tests']}
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
        rec = '' if d['kind'] == 'main' else ' (EPROJ recording)'
        _title(fig, f'{sub} · {s}{rec} · step 2 · which test each channel failed, per block')
        ax = fig.add_axes([0.07, 0.08, 0.60, 0.80])
        cols = ['prep'] + blocks
        M = np.zeros((len(ch), len(cols)))
        for i, c in enumerate(ch):
            if c in d['pre_bads']:
                M[i, 0] = 1
            for j, b in enumerate(blocks, start=1):
                f = tests.get((b, c), '')
                if f:
                    M[i, j] = 1
                    ax.text(j, i, ''.join(LETTER[x] for x in f.split()), ha='center', va='center',
                            fontsize=6.5, color='white', fontweight='bold')
        ax.imshow(M, aspect='auto', cmap=matplotlib.colors.ListedColormap(['#F3F4F6', BAD]),
                  vmin=0, vmax=1, interpolation='nearest')
        ax.set_yticks(range(len(ch)))
        ax.set_yticklabels(ch, fontsize=8)
        for t, c in zip(ax.get_yticklabels(), ch):
            if c in d['bads']:
                t.set_color(BAD)
                t.set_fontweight('bold')
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=60, ha='right', fontsize=7.5)
        ax.tick_params(length=0)
        lines = [f'Removed ({len(d["bads"])} of {len(d["ch"])}):'] if d['bads'] else ['No channel removed.']
        for c in ps.channel_order(d['bads']):
            r = d['reasons'].get(c, [''])
            head = '; '.join(r[:2]) if r[0].startswith('fails in') else r[0]
            k = 2 if r[0].startswith('fails in') else 1
            more = f' (+{len(r) - k} more)' if len(r) > k else ''
            lines.append(f'{c}: {head}{more}')
        lines += ['', 'F flat · D deviation · C correlation', 'H high-frequency noise · L 50 Hz residual',
                  'prep = interpolated in preprocessing',
                  f'Removed = failing in blocks covering ≥ {100 * sp.BAD_TIME_FRAC:.0f}% of the time',
                  f'Reference rounds: {d["rounds"]}']
        import textwrap
        wrapped = [w for ln in lines for w in (textwrap.wrap(ln, 52, subsequent_indent='   ') or [''])]
        fig.text(0.70, 0.86, '\n'.join(wrapped[:34]), va='top', fontsize=9.5, color=INK)
    return fig


def _test_table(d):
    """Per channel, the worst value over blocks of each test."""
    import pandas as pd
    t = pd.DataFrame(d['tests'])
    if t.empty:
        return None
    t['abs_dev'] = t['deviation_z'].abs()
    return t.groupby('channel').agg(dev=('abs_dev', 'max'), corr=('low_corr_fraction', 'max'),
                                    hf=('hf_noise_z', 'max'), line=('line_noise_db', 'max'))


def fig_qc_values(sub, s, d):
    g = _test_table(d)
    ch = ps.channel_order(d['ch'])
    panels = [('dev', 'Deviation, |robust z|', 'qc_dev_z', sp.DEV_Z, 1),
              ('corr', 'Low-correlation windows (%)', 'qc_corr_pct', 100 * sp.CORR_BAD_FRAC, 100),
              ('hf', 'High-frequency noise, robust z', 'qc_hf_z', sp.HF_Z, 1),
              ('line', '50 Hz residual (dB vs 44–56 Hz)', 'qc_line_db', sp.LINE_DB_MAX, 1)]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(4, 1, figsize=(SLIDE_W, SLIDE_H), sharex=True, layout='constrained')
        rec = '' if d['kind'] == 'main' else ' (EPROJ recording)'
        _title(fig, f'{sub} · {s}{rec} · step 2 · test values per channel (worst block), dashed = threshold')
        x = np.arange(len(ch))
        for ax, (k, name, sc, thr, mul) in zip(axes, panels):
            v = np.array([g.loc[c, k] * mul if g is not None and c in g.index else np.nan for c in ch])
            _check(sc, v)
            col = [BAD if c in d['bads'] else '#6B7280' for c in ch]
            lo, hi = SCALES[sc]
            ax.bar(x, np.clip(v, lo, hi) - lo, bottom=lo, color=col, width=0.75)
            ax.axhline(thr, color=BAD, ls='--', lw=1)
            ax.set_ylim(lo, hi)
            ax.set_ylabel(name, fontsize=9.5)
            _style(ax)
        axes[-1].set_xticks(x)
        axes[-1].set_xticklabels(ch, rotation=90, fontsize=9)
    return fig


def fig_qc_sessions(sub, D, sessions):
    import pandas as pd
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), layout='constrained')
        _title(fig, f'{sub} · step 2 · sessions compared: is one session noisier?')
        gs = fig.add_gridspec(2, 3)
        cols = plt.get_cmap('tab10')
        # A: removed channels per session, by first reason
        ax = fig.add_subplot(gs[0, 0])
        kinds = ['prep', 'flat', 'deviation', 'correlation', 'hf_noise', 'line_noise']
        bottom = np.zeros(len(sessions))
        for ki, k in enumerate(kinds):
            n = []
            for s in sessions:
                d = D[s].get('main')
                cnt = 0
                for c in (d['bads'] if d else []):
                    r = next((x for x in d['reasons'][c] if not x.startswith('fails in')), '')
                    first = 'prep' if r.startswith('interpolated') else next(
                        (kk for kk in kinds[1:] if WHY_KEY[kk] in r), 'deviation')
                    cnt += first == k
                n.append(cnt)
            ax.bar(sessions, n, bottom=bottom, color=cols(ki), label=k)
            bottom += n
        ax.set_title('A · channels removed (main file)', loc='left', fontsize=12)
        ax.legend(fontsize=8, frameon=False)
        _style(ax)
        # B: % segments rejected per condition
        ax = fig.add_subplot(gs[0, 1:])
        w = 0.8 / len(sessions)
        for i, s in enumerate(sessions):
            v = []
            for key, *_ in CONDS:
                src = _src(D[s], key)
                v.append(100 * (~src['seg'][key]['good']).mean() if src else np.nan)
            ax.bar(np.arange(len(CONDS)) + i * w, v, width=w, label=s)
        ax.set_xticks(np.arange(len(CONDS)) + w * (len(sessions) - 1) / 2)
        ax.set_xticklabels([c[1] for c in CONDS])
        ax.set_ylabel('% segments rejected')
        ax.set_ylim(0, 100)
        ax.set_title('B · segments rejected (amplitude rule)', loc='left', fontsize=12)
        ax.legend(frameon=False, fontsize=9)
        _style(ax)
        # C: 50 Hz residual per channel x session
        ax = fig.add_subplot(gs[1, :2])
        names = ps.channel_order(sorted({c for s in sessions for k in D[s] for c in D[s][k]['ch']}))
        M = np.full((len(sessions), len(names)), np.nan)
        for i, s in enumerate(sessions):
            d = D[s].get('main')
            g = _test_table(d) if d else None
            if g is not None:
                for j, c in enumerate(names):
                    if c in g.index:
                        M[i, j] = g.loc[c, 'line']
        _check('qc_line_db', M)
        im = ax.imshow(M, aspect='auto', cmap='magma', vmin=SCALES['qc_line_db'][0],
                       vmax=SCALES['qc_line_db'][1])
        ax.set_yticks(range(len(sessions)))
        ax.set_yticklabels(sessions)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=8)
        ax.set_title('C · 50 Hz residual (dB, worst block); bright = notch not enough', loc='left',
                     fontsize=12)
        fig.colorbar(im, ax=ax, shrink=0.8)
        # D: ICA components removed
        ax = fig.add_subplot(gs[1, 2])
        types = sorted({k for s in sessions for k in (D[s].get('main') or {}).get('ica', {})
                        if k != 'ica_removed'})
        bottom = np.zeros(len(sessions))
        for ti, t in enumerate(types):
            v = np.array([float((D[s].get('main') or {}).get('ica', {}).get(t, 0) or 0) for s in sessions])
            ax.bar(sessions, v, bottom=bottom, color=cols(ti), label=t.replace('ica_removed_', ''))
            bottom += v
        ax.set_title('D · ICA components removed', loc='left', fontsize=12)
        if types:
            ax.legend(fontsize=8, frameon=False)
        _style(ax)
    return fig


WHY_KEY = {'flat': 'flat', 'deviation': 'deviation', 'correlation': 'correlation',
           'hf_noise': 'high-frequency', 'line_noise': '50 Hz'}


# ---------------------------------------------------------------------------
# step 3: reference
# ---------------------------------------------------------------------------
def fig_reference(sub, s, S):
    src = _src(S, REF_COND)
    if src is None or src['old_ref'].get(REF_COND) is None:
        return None
    f = src['freqs']
    m = band_mask(f, *SCALES['psd_hz'])
    d = src['seg'][REF_COND]
    new = 10 * np.log10(d['psd'][d['good']].astype(float).mean(0))
    old = 10 * np.log10(src['old_ref'][REF_COND])
    _check('psd_db', new[src['good']][:, m])
    pos = ps.grid_pos(src['ch'])

    def draw(ax, n):
        j = src['ch'].index(n)
        ax.plot(f[m], old[j, m], color='#9CA3AF', ls='--', lw=1.0)
        if src['good'][j]:
            ax.plot(f[m], new[j, m], color=_cond(REF_COND)[2], lw=1.1)
        _logx(ax, *SCALES['psd_hz'], labels=False)
        ax.set_ylim(SCALES['psd_db'])

    def key(k):
        draw(k, 'Cz' if 'Cz' in pos else next(iter(pos)))
        _logx(k, *SCALES['psd_hz'], ticks=(1, 4, 13, 30, 45))
        k.set_xlabel('Hz', fontsize=10)
        k.set_ylabel('dB re 1 µV²/Hz', fontsize=10)
        k.set_title('axes of every box', fontsize=10, color=MUTED)

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
        _title(fig, f'{sub} · {s} · step 3 · old average (grey dashed) vs robust average reference, '
                    f'{_cond(REF_COND)[1]}')
        head_layout(fig, pos, draw,
                    lambda n: (n + ('' if _ok(src, n) else ' removed'), INK if _ok(src, n) else BAD), key)
        fig.legend([Line2D([], [], color='#9CA3AF', ls='--'), Line2D([], [], color=_cond(REF_COND)[2])],
                   ['average of all channels (checkpoint)', 'average of good channels only'],
                   loc='upper right', bbox_to_anchor=(0.99, 0.88), frameon=False, fontsize=11)
    return fig


def fig_bipolar(sub, s, S):
    src = S.get('main')
    if src is None or not src['pairs']:
        return None
    f = src['freqs']
    m = band_mask(f, *SCALES['psd_hz'])
    pos = {f'{a}–{b}': p for a, b, p in src['pairs']}
    keys = [c[0] for c in CONDS if src['bipolar'].get(c[0]) is not None]

    def draw(ax, name):
        i = list(pos).index(name)
        for k in keys:
            ax.plot(f[m], 10 * np.log10(src['bipolar'][k][i, m]), color=_cond(k)[2],
                    ls=_cond(k)[3], lw=1.0)
        _logx(ax, *SCALES['psd_hz'], labels=False)
        ax.set_ylim(SCALES['psd_db'])

    def key(k):
        draw(k, next(iter(pos)))
        _logx(k, *SCALES['psd_hz'], ticks=(1, 4, 13, 30, 45))
        k.set_xlabel('Hz', fontsize=10)
        k.set_ylabel('dB re 1 µV²/Hz', fontsize=10)

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
        _title(fig, f'{sub} · {s} · step 3 · bipolar check: neighbouring good channels, front − back')
        head_layout(fig, pos, draw, lambda n: (n, INK), key)
        fig.legend([Line2D([], [], color=_cond(k)[2], ls=_cond(k)[3], lw=2) for k in keys],
                   [_cond(k)[1] for k in keys], loc='upper right', bbox_to_anchor=(0.99, 0.88),
                   frameon=False, fontsize=11)
    return fig


# ---------------------------------------------------------------------------
# step 4: trials
# ---------------------------------------------------------------------------
def fig_trials(sub, D, sessions):
    rows = []
    for key, name, *_ in CONDS:
        cells = []
        for s in sessions:
            src = _src(D[s], key)
            if src is None:
                cells.append('not recorded')
                continue
            g = src['seg'][key]['good']
            cells.append(f'{int(g.sum())} / {len(g)} ({100 * g.mean():.0f}%)')
        rows.append([f'{name} (2.5 s segments)'] + cells)
    for key, name, _ in WM_CONDS + [('eproj', 'EPROJ questions', None)]:
        cells = []
        for s in sessions:
            e = None
            for kind in ('main', 'eproj'):
                d = D[s].get(kind)
                if d and key in d['epochs']:
                    e = d['epochs'][key]
            cells.append('not recorded' if e is None else
                         f'{int(e["good"].sum())} / {len(e["good"])} ({100 * e["good"].mean():.0f}%)')
        rows.append([f'{name} (epochs)'] + cells)
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
        _title(fig, f'{sub} · step 4 · trials kept / all (rejected: any good channel > '
                    f'{sp.P2P_MAX_UV:g} µV or < {sp.P2P_MIN_UV:g} µV peak-to-peak)')
        ax = fig.add_axes([0.02, 0.05, 0.96, 0.82])
        ax.axis('off')
        t = ax.table(cellText=rows, colLabels=['Condition'] + sessions, loc='upper center',
                     cellLoc='left')
        t.auto_set_font_size(False)
        t.set_fontsize(12)
        t.scale(1, 2.0)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor('#D1D5DB')
            if r == 0 or c == 0:
                cell.set_text_props(fontweight='bold')
    return fig


# ---------------------------------------------------------------------------
# step 5: spectra
# ---------------------------------------------------------------------------
def fig_overview(sub, s, S, spec, periodic):
    names = ps.channel_order(sorted({c for k in S for c in S[k]['ch']}))
    pos = ps.grid_pos(names)
    keys = [c[0] for c in CONDS if spec.get(c[0]) is not None]

    def draw(ax, n):
        for k in keys:
            sd = spec[k]
            if not _ok(sd['src'], n):
                continue
            if periodic:
                r = periodic_of(S, k, n)
                if r is not None:
                    ax.plot(r['f'], 10 * r['periodic'], color=_cond(k)[2], ls=_cond(k)[3], lw=1.0)
            else:
                f = sd['src']['freqs']
                m = band_mask(f, *SCALES['psd_hz'])
                ax.plot(f[m], sd['m'][sd['src']['ch'].index(n), m], color=_cond(k)[2],
                        ls=_cond(k)[3], lw=1.0)
        _logx(ax, *SCALES['psd_hz'], labels=False)
        ax.set_ylim(SCALES['periodic_db' if periodic else 'psd_db'])
        if periodic:
            ax.axhline(0, color='#D1D5DB', lw=0.6)

    def label(n):
        ok = any(_ok(spec[k]['src'], n) for k in keys)
        return (n + ('' if ok else ' removed'), INK if ok else BAD)

    def key(k):
        draw(k, 'Cz' if 'Cz' in pos else next(iter(pos)))
        _logx(k, *SCALES['psd_hz'], ticks=(1, 4, 13, 30, 45))
        k.set_xlabel('Hz', fontsize=10)
        k.set_ylabel('dB above 1/f' if periodic else 'dB re 1 µV²/Hz', fontsize=10)
        k.set_title('axes of every box', fontsize=10, color=MUTED)

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
        _title(fig, f'{sub} · {s} · step 5 · every electrode, ' +
               ('1/f removed (periodic power)' if periodic else 'power spectrum'))
        head_layout(fig, pos, draw, label, key)
        fig.legend([Line2D([], [], color=_cond(k)[2], ls=_cond(k)[3], lw=2) for k in keys],
                   [_cond(k)[1] for k in keys], loc='upper right', bbox_to_anchor=(0.99, 0.88),
                   frameon=False, fontsize=11)
    return fig


def fig_exponent(sub, D, sessions):
    names = ps.channel_order(sorted({c for s in sessions for k in D[s] for c in D[s][k]['ch']}))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(sessions), figsize=(SLIDE_W, SLIDE_H), squeeze=False,
                                 layout='constrained', sharey=True)
        _title(fig, f'{sub} · step 5 · 1/f exponent per channel and condition '
                    f'(· = fit R² < {sp.FIT_MIN_R2}; grey = removed channel)')
        im = None
        for ax, s in zip(axes[0], sessions):
            M = np.full((len(names), len(CONDS)), np.nan)
            low = []
            for j, (k, *_) in enumerate(CONDS):
                for i, n in enumerate(names):
                    r = periodic_of(D[s], k, n)
                    if r is not None:
                        M[i, j] = r['exponent']
                        if r['r2'] < sp.FIT_MIN_R2:
                            low.append((j, i))
            _check('exponent', M)
            cmap = plt.get_cmap('viridis').copy()
            cmap.set_bad('#E5E7EB')
            im = ax.imshow(M, aspect='auto', cmap=cmap, vmin=SCALES['exponent'][0],
                           vmax=SCALES['exponent'][1], interpolation='nearest')
            for j, i in low:
                ax.plot(j, i, 'w.', ms=4)
            ax.set_xticks(range(len(CONDS)))
            ax.set_xticklabels([c[1] for c in CONDS], rotation=45, ha='right', fontsize=9)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=8)
            ax.set_title(s, fontsize=13, fontweight='bold')
        if im is not None:
            fig.colorbar(im, ax=axes, shrink=0.8, label='1/f exponent')
    return fig


def fig_channel(sub, n, D, sessions, spec):
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, len(sessions), figsize=(SLIDE_W, SLIDE_H), squeeze=False,
                                 layout='constrained', sharey='row')
        _title(fig, f'{sub} · {n} · step 5 · power spectrum (top) and 1/f removed (bottom)')
        present = set()
        for col, s in enumerate(sessions):
            a0, a1 = axes[0, col], axes[1, col]
            any_ok = False
            for k, name, c, ls in CONDS:
                sd = spec[s].get(k)
                if sd is None or not _ok(sd['src'], n):
                    continue
                any_ok = True
                present.add(k)
                f = sd['src']['freqs']
                m = band_mask(f, *SCALES['psd_hz'])
                j = sd['src']['ch'].index(n)
                _check('psd_db', sd['m'][j, m])
                if sd['lo'] is not None:
                    a0.fill_between(f[m], sd['lo'][j, m], sd['hi'][j, m], color=c, alpha=0.15, lw=0)
                a0.plot(f[m], sd['m'][j, m], color=c, ls=ls, lw=1.5)
                r = periodic_of(D[s], k, n)
                if r is not None:
                    _check('periodic_db', 10 * r['periodic'])
                    a1.plot(r['f'], 10 * r['periodic'], color=c, ls=ls, lw=1.5)
            bad = not any_ok
            a0.set_title(s + ('  ·  removed (bad channel)' if bad else ''), fontsize=14,
                         fontweight='bold', color=BAD if bad else INK)
            for a, sc in ((a0, 'psd_db'), (a1, 'periodic_db')):
                _logx(a, *SCALES['psd_hz'])
                a.set_ylim(SCALES[sc])
                _style(a)
            a1.axhline(0, color='#D1D5DB', lw=0.8)
            a1.set_xlabel('Frequency (Hz)')
        axes[0, 0].set_ylabel('Power (dB re 1 µV²/Hz)')
        axes[1, 0].set_ylabel('Power above 1/f (dB)')
        _legend(fig, [k for k, *_ in CONDS if k in present])
    return fig


# ---------------------------------------------------------------------------
# step 6: spectrograms with band lines
# ---------------------------------------------------------------------------
def _smooth(v, good, block):
    """Mean of the SMOOTH neighbouring good values in the same block."""
    out = np.full(len(v), np.nan)
    h = SMOOTH // 2
    idx = np.arange(len(v))
    for i in range(len(v)):
        w = (block == block[i]) & (np.abs(idx - i) <= h) & good & np.isfinite(v)
        if w.sum() >= sp.SPRINT_MIN_GOOD:
            out[i] = v[w].mean()
    return out


def spec_blocks(S, cond, n, periodic):
    """[(t minutes, Z (n, f) dB, f, good, {band: line})] per block of one condition."""
    src = _src(S, cond)
    if not _ok(src, n):
        return None
    d = src['seg'][cond]
    j = src['ch'].index(n)
    if periodic:
        sr = src['sprint'].get(cond)
        if sr is None:
            return None
        f = sr['f']
        Z = 10 * sr['periodic'][:, j].astype(float)
    else:
        f = src['freqs']
        Z = 10 * np.log10(d['psd'][:, j].astype(float))
    out = []
    for b in dict.fromkeys(d['block']):
        m = d['block'] == b
        t = d['t'][m] / 60
        lines = {}
        for key, _, lo, hi, _ in BANDS:
            bm = band_mask(f, lo, hi)
            if periodic:
                v = Z[m][:, bm].mean(1) if bm.any() else np.full(m.sum(), np.nan)
            else:
                v = 10 * np.log10(d['psd'][m][:, j][:, bm].astype(float).mean(1))
                v = _smooth(v, d['good'][m], d['block'][m])
            lines[key] = v
        out.append((t, Z[m], f, d['good'][m], lines))
    return out


def fig_spectrogram(sub, n, D, sessions, dur, periodic):
    step = sp.SEG_S / 60
    gap = 0.4
    zsc = 'spec_periodic_db' if periodic else 'spec_db'
    lsc = 'band_periodic_db' if periodic else 'band_db'
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad('#D1D5DB')
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), layout='constrained')
        what = '1/f removed (SPRiNT, 12.5 s windows)' if periodic else 'power'
        _title(fig, f'{sub} · {n} · step 6 · spectrograms, {what}; lines = band power '
                    f'({SMOOTH}-segment mean)  ·  grey = rejected segment')
        gs = fig.add_gridspec(2 * len(sessions), len(SPEC_CONDS),
                              width_ratios=[dur[k] for k in SPEC_CONDS],
                              height_ratios=[3, 1.3] * len(sessions))
        im, axes = None, []
        for i, s in enumerate(sessions):
            for jj, k in enumerate(SPEC_CONDS):
                ax = fig.add_subplot(gs[2 * i, jj])
                lx = fig.add_subplot(gs[2 * i + 1, jj], sharex=ax)
                axes.append(ax)
                got = spec_blocks(D[s], k, n, periodic)
                if got is None:
                    src = _src(D[s], k)
                    _empty(ax, 'not recorded' if src is None else
                           ('removed (bad channel)' if not _ok(src, n) else 'no fit'),
                           MUTED if src is None else BAD)
                    lx.axis('off')
                else:
                    off = 0.0
                    for b, (t, Z, f, gd, lines) in enumerate(got):
                        fm = band_mask(f, *SCALES['spec_hz'])
                        Zp = np.where(gd[:, None], Z[:, fm], np.nan)
                        _check(zsc, Zp)
                        fe = f[fm]
                        fedge = np.concatenate([fe - 0.5, [fe[-1] + 0.5]])
                        tedge = np.concatenate([t - step / 2, [t[-1] + step / 2]]) + off + step / 2
                        im = ax.pcolormesh(tedge, fedge, Zp.T, cmap=cmap, vmin=SCALES[zsc][0],
                                           vmax=SCALES[zsc][1], shading='flat', rasterized=True)
                        tc = t + off + step / 2
                        for key, _, _, _, col in BANDS:
                            _check(lsc, lines[key])
                            lx.plot(tc, lines[key], color=col, lw=1.2)
                        if b:
                            ax.axvline(off - gap / 2, color='white', lw=2.5)
                        off = tedge[-1] + gap
                    ax.set_ylim(*SCALES['spec_hz'])
                    ax.set_yticks([4, 8, 13, 30, 45])
                    lx.set_ylim(SCALES[lsc])
                    _style(lx)
                    lx.tick_params(labelsize=8)
                ax.set_xlim(0, dur[k])
                plt.setp(ax.get_xticklabels(), visible=False)
                if i == 0:
                    ax.set_title(_cond(k)[1], fontsize=14, fontweight='bold')
                if jj == 0:
                    ax.set_ylabel(f'{s}\nHz', fontsize=11)
                    lx.set_ylabel('dB', fontsize=9)
                ax.tick_params(labelsize=9, length=2)
        fig.supxlabel('minutes from block start', fontsize=12)
        if im is not None:
            cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01, aspect=30)
            cb.set_label('dB above 1/f' if periodic else 'Power (dB re 1 µV²/Hz)')
        fig.legend([Line2D([], [], color=b[4], lw=2) for b in BANDS], [b[1] for b in BANDS],
                   loc='outside lower right', ncol=3, frameon=False, fontsize=11)
    return fig


# ---------------------------------------------------------------------------
# step 7: epochs
# ---------------------------------------------------------------------------
def _epochs(S, key):
    for kind in ('main', 'eproj'):
        d = S.get(kind)
        if d and key in d['epochs']:
            return d['epochs'][key]
    return None


def _tf_change(P, times, base):
    """P (n, f, t) power -> dB change of the epoch mean vs the baseline mean, (f, t)."""
    m = np.nanmean(P, 0)
    bm = (times >= base[0]) & (times <= base[1])
    b = np.nanmean(m[:, bm], 1, keepdims=True)
    return 10 * np.log10(m / b)


def _band_line(P, times, base, lo, hi, rng):
    """Band power (mean over the band's wavelet frequencies) per epoch -> dB change
    of the mean vs baseline, with a bootstrap 95% band over epochs."""
    fm = band_mask(sp.TF_FREQS, max(lo, sp.TF_FREQS[0]), hi)
    X = np.nanmean(P[:, fm], 1)                          # (n, t)
    bm = (times >= base[0]) & (times <= base[1])
    base_v = np.nanmean(X[:, bm], 1)                     # (n,)

    def stat(idx):
        with np.errstate(invalid='ignore', divide='ignore'):
            return 10 * np.log10(np.nanmean(X[idx], -2) / np.nanmean(base_v[idx], -1)[..., None])
    n = len(X)
    m = stat(np.arange(n))
    if n < 4:
        return m, None, None
    B = stat(rng.integers(0, n, (N_BOOT, n)))
    lo_, hi_ = np.nanpercentile(B, [2.5, 97.5], axis=0)
    return m, lo_, hi_


def fig_wm_tf(sub, s, S):
    present = [(k, nm, c) for k, nm, c in WM_CONDS if _epochs(S, k) is not None]
    if not present:
        return None
    cmap = plt.get_cmap('RdBu_r')
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(sp.EPOCH_ROIS), len(present), figsize=(SLIDE_W, SLIDE_H),
                                 squeeze=False, layout='constrained', sharex=True, sharey=True)
        _title(fig, f'{sub} · {s} · step 7 · working memory: power change vs −0.2–0 s '
                    '(dashed = next stimulus, median SOA)')
        im = None
        for c, (k, nm, _) in enumerate(present):
            e = _epochs(S, k)
            P = e['power'][e['good']]
            for r, (rk, rname, _) in enumerate(sp.EPOCH_ROIS):
                ax = axes[r, c]
                if not len(P) or np.all(np.isnan(P[:, r])):
                    _empty(ax, 'no good channel / epoch')
                    continue
                Z = _tf_change(P[:, r], e['times'], WM_BASE)
                _check('tf_change_db', Z)
                im = ax.pcolormesh(e['times'], sp.TF_FREQS, Z, cmap=cmap, shading='nearest',
                                   vmin=SCALES['tf_change_db'][0], vmax=SCALES['tf_change_db'][1],
                                   rasterized=True)
                ax.axvline(0, color='k', lw=0.8)
                if np.isfinite(e['soa']) and e['soa'] < sp.WM_EPOCH[1]:
                    ax.axvline(e['soa'], color='k', lw=0.8, ls='--')
                ax.set_yscale('log')
                ax.set_ylim(*SCALES['tf_hz'])
                ax.set_yticks([2, 4, 8, 13, 30, 40])
                ax.set_yticklabels(['2', '4', '8', '13', '30', '40'])
                ax.minorticks_off()
                ax.set_xlim(*sp.WM_EPOCH)
                if r == 0:
                    ax.set_title(f'{nm} (n = {len(P)})', fontsize=12, fontweight='bold')
                if c == 0:
                    ax.set_ylabel(f'{rname}\nHz', fontsize=11)
                if r == len(sp.EPOCH_ROIS) - 1:
                    ax.set_xlabel('s from stimulus')
        if im is not None:
            fig.colorbar(im, ax=axes, shrink=0.8, label='dB vs baseline')
    return fig


def fig_epoch_lines(sub, s, S, which, rng):
    if which == 'wm':
        groups = [(k, nm, c, _epochs(S, k)) for k, nm, c in WM_CONDS if _epochs(S, k) is not None]
        groups = [(nm, c, e, np.ones(len(e['good']), bool)) for k, nm, c, e in groups]
        win, base, xl = sp.WM_EPOCH, WM_BASE, 's from stimulus'
        title = f'{sub} · {s} · step 7 · working memory: band power averaged over epochs (95% CI)'
    else:
        e = _epochs(S, 'eproj')
        if e is None:
            return None
        groups = [(nm, c, e, e['group'] == g) for g, nm, c in EPROJ_GROUPS if (e['group'] == g).any()]
        win, base, xl = sp.EPROJ_EPOCH, EPROJ_BASE, 's from question onset'
        title = (f'{sub} · {s} · step 7 · EPROJ: band power averaged over questions (95% CI); '
                 'each trial only its own fixation + question')
    if not groups:
        return None
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(BANDS), len(sp.EPOCH_ROIS), figsize=(SLIDE_W, SLIDE_H),
                                 squeeze=False, layout='constrained', sharex=True, sharey=True)
        _title(fig, title)
        for c, (rk, rname, _) in enumerate(sp.EPOCH_ROIS):
            for r, (bk, bname, lo, hi, _) in enumerate(BANDS):
                ax = axes[r, c]
                for nm, col, e, sel in groups:
                    P = e['power'][e['good'] & sel][:, c]
                    if not len(P) or np.all(np.isnan(P)):
                        continue
                    m, l, h = _band_line(P, e['times'], base, lo, hi, rng)
                    _check('epoch_band_db', m)
                    if l is not None:
                        ax.fill_between(e['times'], l, h, color=col, alpha=0.18, lw=0)
                    ax.plot(e['times'], m, color=col, lw=1.4, label=f'{nm} (n = {len(P)})')
                ax.axvline(0, color='k', lw=0.8)
                ax.axhline(0, color='#D1D5DB', lw=0.8)
                ax.axvspan(*base, color='#F3F4F6', zorder=0)
                ax.set_xlim(*win)
                ax.set_ylim(SCALES['epoch_band_db'])
                _style(ax)
                if r == 0:
                    ax.set_title(rname, fontsize=12, fontweight='bold')
                if c == 0:
                    ax.set_ylabel(f'{bname}\ndB vs baseline', fontsize=10)
                if r == len(BANDS) - 1:
                    ax.set_xlabel(xl)
        seen = {}
        for ax in axes.flat:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(ll.split(' (n')[0], (hh, ll))
        if seen:
            fig.legend([v[0] for v in seen.values()], [v[1] for v in seen.values()],
                       loc='outside lower center', ncol=len(seen), frameon=False, fontsize=11)
        if which == 'wm':
            fig.text(0.01, 0.005, 'Delta (1–4 Hz) is drawn from 2 Hz (lowest wavelet) and its '
                     '0.2 s baseline is shorter than one delta cycle: read delta for shape, not size.',
                     fontsize=9, color=MUTED)
    return fig


def fig_eproj_tf(sub, s, S):
    e = _epochs(S, 'eproj')
    if e is None:
        return None
    P = e['power'][e['good']]
    cmap = plt.get_cmap('RdBu_r')
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), layout='constrained')
        _title(fig, f'{sub} · {s} · step 7 · EPROJ: power change vs −3 to −0.5 s, all questions '
                    f'(n = {len(P)}); blank = outside the trial')
        gs = fig.add_gridspec(2, len(sp.EPOCH_ROIS), height_ratios=[4, 1])
        im, axs = None, []
        for c, (rk, rname, _) in enumerate(sp.EPOCH_ROIS):
            ax = fig.add_subplot(gs[0, c])
            axs.append(ax)
            if not len(P) or np.all(np.isnan(P[:, c])):
                _empty(ax, 'no good channel / epoch')
                continue
            Z = _tf_change(P[:, c], e['times'], EPROJ_BASE)
            _check('tf_change_db', Z)
            im = ax.pcolormesh(e['times'], sp.TF_FREQS, Z, cmap=cmap, shading='nearest',
                               vmin=SCALES['tf_change_db'][0], vmax=SCALES['tf_change_db'][1],
                               rasterized=True)
            ax.axvline(0, color='k', lw=0.8)
            ax.set_yscale('log')
            ax.set_ylim(*SCALES['tf_hz'])
            ax.set_yticks([2, 4, 8, 13, 30, 40])
            ax.set_yticklabels(['2', '4', '8', '13', '30', '40'])
            ax.minorticks_off()
            ax.set_xlim(*sp.EPROJ_EPOCH)
            ax.set_title(rname, fontsize=12, fontweight='bold')
            if c == 0:
                ax.set_ylabel('Hz')
            nx = fig.add_subplot(gs[1, c], sharex=ax)
            cnt = np.sum(np.isfinite(P[:, c, 0, :]), 0)
            nx.fill_between(e['times'], cnt, color='#9CA3AF', lw=0)
            nx.set_ylim(0, max(len(P), 1))
            nx.set_ylabel('trials\nwith data', fontsize=9)
            nx.set_xlabel('s from question onset')
            _style(nx)
        if im is not None:
            fig.colorbar(im, ax=axs, shrink=0.8, label='dB vs baseline')
    return fig


# ---------------------------------------------------------------------------
# step 8: meditation alpha
# ---------------------------------------------------------------------------
def _roi_idx(src):
    return [src['ch'].index(c) for c in cfg.ROIS[ALPHA_ROI] if _ok(src, c)]


def alpha_series(S, cond, periodic):
    """(t minutes, smoothed posterior alpha dB, raw per-segment dB) of one condition."""
    src = _src(S, cond)
    if src is None:
        return None
    js = _roi_idx(src)
    if not js:
        return None
    d = src['seg'][cond]
    t = np.zeros(len(d['t']))
    off = 0.0
    for b in dict.fromkeys(d['block']):
        m = d['block'] == b
        t[m] = d['t'][m] + off
        off = t[m].max() + sp.SEG_S
    if periodic:
        sr = src['sprint'].get(cond)
        if sr is None:
            return None
        am = band_mask(sr['f'], 8, 13)
        v = 10 * np.nanmean(sr['periodic'][:, js][:, :, am], (1, 2))
        return t / 60, v, v
    am = band_mask(src['freqs'], 8, 13)
    v = 10 * np.log10(d['psd'][:, js][:, :, am].astype(float).mean((1, 2)))
    v = np.where(d['good'], v, np.nan)
    return t / 60, _smooth(v, d['good'], d['block']), v


def _ref_ci(v, rng):
    v = v[np.isfinite(v)]
    if len(v) < 4:
        return (np.nanmean(v), np.nan, np.nan) if len(v) else None
    n = len(v)
    L = min(4, n)
    nb = -(-n // L)
    st = rng.integers(0, n - L + 1, size=(N_BOOT, nb))
    idx = (st[:, :, None] + np.arange(L)).reshape(N_BOOT, -1)[:, :n]
    B = v[idx].mean(1)
    return v.mean(), *np.percentile(B, [2.5, 97.5])


def first_stay_below(t, v, level):
    """First time (min) from which v stays below level for STAY_BELOW_S."""
    need = int(np.ceil(STAY_BELOW_S / sp.SEG_S))
    run = 0
    for i, x in enumerate(v):
        run = run + 1 if np.isfinite(x) and x < level else 0
        if run >= need:
            return t[i - need + 1]
    return None


def fig_med_alpha(sub, D, sessions, rng, tmax):
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(sessions), 2, figsize=(SLIDE_W, SLIDE_H), squeeze=False,
                                 layout='constrained', sharex=True)
        _title(fig, f'{sub} · step 8 · posterior alpha (8–13 Hz) during meditation vs rest; '
                    f'line = first time it stays below rest EC for ≥ {STAY_BELOW_S} s')
        for i, s in enumerate(sessions):
            for c, periodic in enumerate((False, True)):
                ax = axes[i, c]
                sc = 'band_periodic_db' if periodic else 'band_db'
                med = alpha_series(D[s], 'meditation', periodic)
                if med is None:
                    _empty(ax, 'meditation not recorded / no posterior channel')
                    continue
                t, v, _ = med
                _check(sc, v)
                for rk in ('rest_ec', 'rest_eo'):
                    r = alpha_series(D[s], rk, periodic)
                    ci = _ref_ci(r[1] if periodic else r[2], rng) if r else None
                    if ci is None:
                        continue
                    col = _cond(rk)[2]
                    ax.axhline(ci[0], color=col, ls='--', lw=1.2, label=f'{_cond(rk)[1]} mean')
                    if np.isfinite(ci[1]):
                        ax.axhspan(ci[1], ci[2], color=col, alpha=0.12, lw=0)
                    if rk == 'rest_ec' and np.isfinite(ci[1]):
                        t0 = first_stay_below(t, v, ci[1])
                        if t0 is not None:
                            ax.axvline(t0, color=BAD, lw=1.5)
                            ax.text(t0, SCALES[sc][1], f' {t0:.1f} min', color=BAD, va='top', fontsize=10)
                ax.plot(t, v, color=_cond('meditation')[2], lw=1.4, label='Meditation')
                ax.set_ylim(SCALES[sc])
                ax.set_xlim(0, tmax)
                _style(ax)
                if i == 0:
                    ax.set_title('power (dB re 1 µV²/Hz)' if not periodic else
                                 '1/f removed (dB above 1/f, SPRiNT)', fontsize=12, fontweight='bold')
                if c == 0:
                    ax.set_ylabel(s, fontsize=12, fontweight='bold')
                if i == len(sessions) - 1:
                    ax.set_xlabel('minutes from meditation start')
        seen = {}
        for ax in axes.flat:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(ll, hh)
        if seen:
            fig.legend(list(seen.values()), list(seen), loc='outside lower center', ncol=len(seen),
                       frameon=False, fontsize=11)
    return fig


def fig_med_peak(sub, D, sessions, tmax):
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(sessions), 2, figsize=(SLIDE_W, SLIDE_H), squeeze=False,
                                 layout='constrained', sharex=True)
        _title(fig, f'{sub} · step 8 · alpha peak frequency and theta − alpha during meditation '
                    '(slower peak + more theta suggests drowsiness)')
        for i, s in enumerate(sessions):
            src = _src(D[s], 'meditation')
            js = _roi_idx(src) if src else []
            if not js:
                _empty(axes[i, 0], 'not recorded')
                _empty(axes[i, 1], 'not recorded')
                continue
            d = src['seg']['meditation']
            t = alpha_series(D[s], 'meditation', False)[0]
            sr = src['sprint'].get('meditation')
            ax = axes[i, 0]
            if sr is not None:
                apf = np.nanmedian(sr['apf'][:, js], 1)
                _check('apf_hz', apf)
                ax.plot(t, apf, '.', color=_cond('meditation')[2], ms=3)
                ax.plot(t, _smooth(apf, np.isfinite(apf), d['block']), color=INK, lw=1.2)
            ax.set_ylim(SCALES['apf_hz'])
            ax.set_ylabel(f'{s}\npeak (Hz)', fontsize=11)
            ax = axes[i, 1]
            th = band_mask(src['freqs'], 4, 8)
            al = band_mask(src['freqs'], 8, 13)
            P = d['psd'][:, js].astype(float).mean(1)
            v = 10 * np.log10(P[:, th].mean(1)) - 10 * np.log10(P[:, al].mean(1))
            v = _smooth(np.where(d['good'], v, np.nan), d['good'], d['block'])
            _check('theta_alpha_db', v)
            ax.plot(t, v, color=INK, lw=1.2)
            ax.axhline(0, color='#D1D5DB', lw=0.8)
            ax.set_ylim(SCALES['theta_alpha_db'])
            ax.set_ylabel('theta − alpha (dB)', fontsize=11)
            for a in axes[i]:
                a.set_xlim(0, tmax)
                _style(a)
            if i == 0:
                axes[i, 0].set_title('alpha peak frequency, posterior (SPRiNT)', fontsize=12,
                                     fontweight='bold')
                axes[i, 1].set_title('theta (4–8) minus alpha (8–13), posterior', fontsize=12,
                                     fontweight='bold')
        for a in axes[-1]:
            a.set_xlabel('minutes from meditation start')
    return fig


def fig_med_maps(sub, D, sessions, tmax):
    import mne
    nwin = int(np.ceil(tmax / MAP_WIN_MIN))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(sessions), nwin, figsize=(SLIDE_W, SLIDE_H), squeeze=False,
                                 layout='constrained')
        _title(fig, f'{sub} · step 8 · where alpha (8–13 Hz) changes during meditation: every '
                    f'{MAP_WIN_MIN:g} min minus rest EC (dB)')
        im = None
        for i, s in enumerate(sessions):
            src = _src(D[s], 'meditation')
            ref = _src(D[s], REF_COND)
            for w in range(nwin):
                ax = axes[i, w]
                ax.axis('off')
                if i == 0:
                    ax.set_title(f'{w * MAP_WIN_MIN:g}–{(w + 1) * MAP_WIN_MIN:g} min', fontsize=10)
            if src is None or ref is None or ref is not src:
                axes[i, 0].text(0.5, 0.5, 'not recorded', ha='center', transform=axes[i, 0].transAxes)
                continue
            gi = np.flatnonzero(src['good'])
            al = band_mask(src['freqs'], 8, 13)
            r = ref['seg'][REF_COND]
            rv = 10 * np.log10(r['psd'][r['good']][:, gi][:, :, al].astype(float).mean((0, 2)))
            d = src['seg']['meditation']
            t = alpha_series(D[s], 'meditation', False)[0]
            info = mne.pick_info(src['info'], gi)
            for w in range(nwin):
                m = (t >= w * MAP_WIN_MIN) & (t < (w + 1) * MAP_WIN_MIN) & d['good']
                if m.sum() < 4:
                    continue
                v = 10 * np.log10(d['psd'][m][:, gi][:, :, al].astype(float).mean((0, 2))) - rv
                _check('alpha_map_db', v)
                im, _ = mne.viz.plot_topomap(v, info, axes=axes[i, w], cmap='RdBu_r',
                                             vlim=SCALES['alpha_map_db'], contours=0, show=False,
                                             sensors=True)
            axes[i, 0].text(-0.15, 0.5, s, transform=axes[i, 0].transAxes, rotation=90,
                            va='center', ha='right', fontsize=12, fontweight='bold')
        if im is not None:
            fig.colorbar(im, ax=axes, shrink=0.7, label='alpha, meditation − rest EC (dB)')
    return fig


# ---------------------------------------------------------------------------
# deck
# ---------------------------------------------------------------------------
def _deck(path, slides):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    blank = prs.slide_layouts[6]
    for sl in slides:
        s = prs.slides.add_slide(blank)
        if sl['kind'] == 'text':
            for y, txt, size, col, bold in ((2.6, sl['title'], sl.get('size', 44), INK, True),
                                            (4.0, sl.get('note', ''), 20, MUTED, False)):
                tf = s.shapes.add_textbox(Inches(0.9), Inches(y), Inches(11.5), Inches(1.3)).text_frame
                tf.word_wrap = True
                r = tf.paragraphs[0].add_run()
                r.text = txt
                r.font.size, r.font.bold = Pt(size), bold
                r.font.color.rgb = RGBColor.from_string(col.lstrip('#'))
        else:
            s.shapes.add_picture(sl['img'], 0, 0, prs.slide_width, prs.slide_height)
        if sl.get('notes'):
            s.notes_slide.notes_text_frame.text = sl['notes']
    prs.save(op.check_path(path))


def _out_dir(results_dir, subjects):
    if len(subjects) == 1:
        sub, sessions = subjects[0][:2]
        return op.new_dir(os.path.join(results_dir, sub), 'standard', sub, sessions)
    folder, _ = op.ANALYSES['standard']
    tag = '_'.join(x[0] for x in subjects)
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    base = os.path.join(results_dir, 'group_analyses', folder, f'{tag}_{stamp}')
    out, k = base, 2
    while os.path.exists(out):
        out, k = f'{base}_{k}', k + 1
    os.makedirs(out)
    return out, f'{tag}_'


def read_subject(results_dir, sub, want, redo=False):
    sub_dir = os.path.join(results_dir, sub)
    if not os.path.isdir(sub_dir):
        print(f'[deck] {sub}: folder not found: {sub_dir}')
        return None
    D = {}
    for s in ga._sessions(sub_dir):
        if want and s not in want:
            continue
        sp.run_session(sub_dir, sub, s, redo)
        got = sp.load_session(os.path.join(sub_dir, s))
        if got:
            D[s] = got
    if not D:
        print(f'[deck] {sub}: nothing computed; left out.')
        return None
    return sub, list(D), D


def build(results_dir, subs, want=None, channels=None, redo=False):
    subjects = [x for x in (read_subject(results_dir, s, want, redo) for s in subs) if x]
    if not subjects:
        print('[deck] nothing to show.')
        return None
    out, prefix = _out_dir(results_dir, subjects)
    fdir = os.path.join(out, 'figures')
    os.makedirs(fdir)
    slides = []

    def add(fig, name, notes=''):
        if fig is None:
            return
        p = op.check_path(os.path.join(fdir, f'{prefix}{len(slides):03d}_{name}.png'))
        fig.savefig(p, dpi=DPI, facecolor='white')
        plt.close(fig)
        slides.append(dict(kind='fig', img=p, notes=notes))

    # fixed time axes: the longest block of each kind over ALL participants and sessions
    dur = {k: 0.5 for k in SPEC_CONDS}
    tmed = 1.0
    for _, sessions, D in subjects:
        for s in sessions:
            for k in SPEC_CONDS:
                src = _src(D[s], k)
                if src is None:
                    continue
                d = src['seg'][k]
                nb = len(set(d['block']))
                dur[k] = max(dur[k], len(d['t']) * sp.SEG_S / 60 + 0.4 * (nb - 1))
            src = _src(D[s], 'meditation')
            if src is not None:
                tmed = max(tmed, len(src['seg']['meditation']['t']) * sp.SEG_S / 60)

    slides.append(dict(kind='text', title='EEG analysis · standard pipeline',
                       note=f'{", ".join(x[0] for x in subjects)} · made '
                            f'{datetime.date.today():%Y-%m-%d} · {sp.VERSION}'))
    add(fig_flowchart(), 'pipeline')
    add(fig_criteria(), 'bad_channel_criteria')
    rng = np.random.default_rng(SEED)
    for sub, sessions, D in subjects:
        print(f'[deck] {sub}: drawing ...')
        slides.append(dict(kind='text', title=sub, note=', '.join(sessions), size=54))
        add(fig_timeline(sub, D, sessions), f'{sub}_step1_blocks')
        for s in sessions:
            for kind in ('main', 'eproj'):
                if kind in D[s]:
                    add(fig_qc_grid(sub, s, D[s][kind]), f'{sub}_{s}_{kind}_step2_tests')
                    add(fig_qc_values(sub, s, D[s][kind]), f'{sub}_{s}_{kind}_step2_values')
        add(fig_qc_sessions(sub, D, sessions), f'{sub}_step2_sessions')
        for s in sessions:
            add(fig_reference(sub, s, D[s]), f'{sub}_{s}_step3_reference')
            add(fig_bipolar(sub, s, D[s]), f'{sub}_{s}_step3_bipolar')
        add(fig_trials(sub, D, sessions), f'{sub}_step4_trials')
        spec = {s: {k: cond_spectrum(D[s], k, rng) for k, *_ in CONDS} for s in sessions}
        for s in sessions:
            add(fig_overview(sub, s, D[s], spec[s], False), f'{sub}_{s}_step5_overview')
            add(fig_overview(sub, s, D[s], spec[s], True), f'{sub}_{s}_step5_overview_1f_removed')
        add(fig_exponent(sub, D, sessions), f'{sub}_step5_exponent')
        names = ps.channel_order(sorted({c for s in sessions for k in D[s] for c in D[s][k]['ch']}))
        if channels:
            names = [n for n in names if n in channels]
        for n in names:
            add(fig_channel(sub, n, D, sessions, spec), f'{sub}_step5_psd_{n}')
        for n in names:
            add(fig_spectrogram(sub, n, D, sessions, dur, False), f'{sub}_step6_spec_{n}')
            add(fig_spectrogram(sub, n, D, sessions, dur, True), f'{sub}_step6_spec_1f_{n}')
        for s in sessions:
            add(fig_wm_tf(sub, s, D[s]), f'{sub}_{s}_step7_wm_tf')
            add(fig_epoch_lines(sub, s, D[s], 'wm', rng), f'{sub}_{s}_step7_wm_bands')
            add(fig_eproj_tf(sub, s, D[s]), f'{sub}_{s}_step7_eproj_tf')
            add(fig_epoch_lines(sub, s, D[s], 'eproj', rng), f'{sub}_{s}_step7_eproj_bands')
        add(fig_med_alpha(sub, D, sessions, rng, tmed), f'{sub}_step8_med_alpha')
        add(fig_med_peak(sub, D, sessions, tmed), f'{sub}_step8_med_peak')
        add(fig_med_maps(sub, D, sessions, tmed), f'{sub}_step8_med_maps')
    deck = os.path.join(out, f'{prefix}analysis_slides.pptx')
    _deck(deck, slides)
    notes = [f'Pipeline: {sp.VERSION}. Numbers from <sub>\\<ses>\\standard_pipeline\\derived_*.pkl.',
             'Bad channels and reasons: <ses>\\standard_pipeline\\bad_channels_*.tsv.',
             'Fixed scales: SCALES at the top of analysis_slides.py.']
    if CLIPPED:
        notes.append('Values outside the fixed scales (1st-99th percentile seen):')
        notes += [f'  {k}: limit {SCALES[k]}, data {v[0]:.2f} to {v[1]:.2f}' for k, v in CLIPPED.items()]
    if len(subjects) == 1:
        op.write_about(out, 'standard', subjects[0][0], subjects[0][1],
                       os.path.join(results_dir, subjects[0][0]), notes=notes)
    else:
        with open(os.path.join(out, 'ABOUT.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join([f'Participants: {", ".join(x[0] for x in subjects)}',
                               *[f'  {x[0]}: {", ".join(x[1])}' for x in subjects], ''] + notes) + '\n')
    for k, v in CLIPPED.items():
        print(f'[deck] NOTE: {k} data run {v[0]:.2f} to {v[1]:.2f}, outside the fixed {SCALES[k]}; '
              'widen it in SCALES if needed')
    print(f'[deck] {len(slides)} slides\n[deck] open: {deck}')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('subjects', nargs='+', help='participants, in deck order')
    ap.add_argument('--ses', nargs='+')
    ap.add_argument('--channels', nargs='+', help='per-channel slides only for these')
    ap.add_argument('--redo', action='store_true', help='recompute standard_pipeline caches')
    a = ap.parse_args()
    build(cfg.RESULTS_DIR, a.subjects, a.ses, a.channels, a.redo)


if __name__ == '__main__':
    main()
