r"""Preliminary look at the data: every channel, every session, every condition,
as one PowerPoint deck that rebuilds itself (one or several participants).

Raw power spectra (no 1/f removal, no scalp maps) for all channels, and
spectrograms of rest and meditation. Little averaging: a spectrum is the mean
over the accepted trials of one condition in one session on one electrode; a
spectrogram shows every 2.5 s trial at its own time.

Source: <sub>\<ses>\gamma\trials_*.npz (accepted trials of the gamma pipeline,
the one standard pipeline for all bands). Nothing is recomputed from the EEG.

Two steps (both done by one run unless --skeleton):
  1. TEMPLATE  ..._preliminary_slides_TEMPLATE.pptx: every figure slide holds a
     full-slide placeholder (named fig:<sub>|<tag>) that says what goes there.
  2. FILLED    ..._preliminary_slides.pptx: the template with every placeholder
     replaced by its figure, covering the whole slide.
  --template <file.pptx> fills an existing (e.g. hand-edited) template instead.

Slides (participants in the order given on the command line)
  Title, then per participant:
    divider       participant and sessions
    data          trials kept per session x condition; bad electrodes
    overview      one per session: every electrode's spectrum on a head layout
    PSD           one per channel: sessions side by side, conditions overlaid
    spectrogram   one per channel: rows = sessions; Rest EO | Rest EC | Meditation

Method
  Trials       2.5 s trials of the gamma pipeline (continuous blocks cut every
               2.5 s; n-back = one trial per stimulus); per trial the -1..0 s
               and 0.25..1.25 s epochs are averaged. Single-taper DPSS, 1 Hz
               resolution, µV²/Hz.
  Rejection    the gamma pipeline's rules; only accepted trials enter spectra.
               In spectrograms rejected trials are drawn grey, not removed.
               Electrodes the pipeline flagged bad are still drawn, marked
               "bad" in red.
  Conditions   Rest EO, Rest EC, Meditation, WM 2-back (visual + auditory
               2-back), EPROJ.
  Spectrum     10·log10(mean PSD over accepted trials), dB re 1 µV²/Hz,
               1-80 Hz on a log axis; notch bins 47-53 Hz left blank. Shaded
               band = 95% moving-block bootstrap interval of the mean (4-trial
               blocks). Same y axis across the sessions of one slide.
  Spectrogram  10·log10 PSD of each trial, 1-45 Hz. x = minutes from block
               start; a white line separates two blocks of the same condition.
               One colour scale per slide (2nd-98th percentile, accepted trials).

Usage
  python prelim_slides.py sub-PAC002 sub-PAC003              # one deck, PAC002 first
  python prelim_slides.py sub-PAC003                         # one participant
  python prelim_slides.py sub-PAC002 sub-PAC003 --skeleton   # template only
  python prelim_slides.py sub-PAC002 sub-PAC003 --template my.pptx
"""
import argparse
import datetime
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config_analysis as cfg
import gamma_analysis as ga
import output_paths as op

CONDS = [('rest_eo', 'Rest EO', ['rest_eo'], '#009E73', (0, (4, 2))),
         ('rest_ec', 'Rest EC', ['rest_ec'], '#0072B2', '-'),
         ('meditation', 'Meditation', ['meditation'], '#CC79A7', '-'),
         ('wm', 'WM 2-back', ['vis2', 'aud2'], '#D55E00', '-'),
         ('eproj', 'EPROJ', ['eproj'], '#6A3D9A', '-')]
SPEC_CONDS = ['rest_eo', 'rest_ec', 'meditation']
PSD_HZ = (1, 80)
SPEC_HZ = (1, 45)
N_BOOT = 1000
DPI = 150
INK, MUTED, BAD = '#1F2937', '#6B7280', '#DC2626'
RC = {'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.edgecolor': '#9CA3AF',
      'axes.linewidth': 0.8, 'xtick.color': MUTED, 'ytick.color': MUTED,
      'axes.labelcolor': INK, 'axes.titlecolor': INK}
SLIDE_W, SLIDE_H = 13.333, 7.5            # 16:9, inches; every figure is this size


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load(ses_dir):
    """{cond: dict(psd (n,ch,f), time, seg, good, ch, good_ch, rec)} + freqs.
    Spectra = mean of the two epochs per trial."""
    gdir = os.path.join(ses_dir, 'gamma')
    out, freqs = {}, None
    for fn in sorted(os.listdir(gdir)):
        if not (fn.startswith('trials_') and fn.endswith('.npz')):
            continue
        z = np.load(os.path.join(gdir, fn))
        meta = json.loads(str(z['meta']))
        freqs = z['freqs']
        ch = [str(c) for c in z['ch_names']]
        for c in meta['conditions']:
            out[c] = dict(psd=z[f'{c}__psd'].astype(float).mean(1), time=z[f'{c}__time'],
                          seg=z[f'{c}__seg'], good=z[f'{c}__good'].astype(bool), ch=ch,
                          good_ch=z['good_ch'].astype(bool), rec=meta['recording'])
    return out, freqs


def load_from_checkpoint(ses_dir, say=print):
    """Same structure as load(), computed in memory straight from the session's
    preprocessed_raw.fif (and eproj checkpoint, if any), WITHOUT the gamma step:
    the checkpoint's own markers are used (not re-read from the recording), and
    nothing is written. Same 2.5 s trials, spectra and rejection rules."""
    import mne
    out, freqs = {}, None
    for kind, fif, _ in ga._recordings(ses_dir):
        raw = mne.io.read_raw_fif(fif, preload=True, verbose='error')
        plan = ga.trial_plan(raw, kind)
        if not plan:
            say(f'[slides]   {kind}: no analysable blocks found in the markers')
            continue
        ch, freqs, psd, rms = ga.trial_spectra(raw, plan)
        names = sorted({p[0] for p in plan})
        idx = {c: np.array([i for i, p in enumerate(plan) if p[0] == c]) for c in names}
        conds = {c: dict(psd=psd[ix], rms=rms[ix]) for c, ix in idx.items()}
        masks, info = ga.reject(conds, ch, freqs)
        for c, ix in idx.items():
            out[c] = dict(psd=psd[ix].astype(float).mean(1),
                          time=np.array([plan[i][2] for i in ix]),
                          seg=np.array([plan[i][1] for i in ix]), good=masks[c],
                          ch=list(ch), good_ch=info['good_ch'], rec=kind)
        del raw
    return out, freqs


def cond_trials(raw, keys):
    """Pooled accepted trials of one condition, or None if not recorded."""
    parts = [raw[k] for k in keys if k in raw]
    if not parts:
        return None
    ch = parts[0]['ch']
    Xs, segs = [], []
    for i, p in enumerate(parts):
        idx = [p['ch'].index(n) for n in ch]
        Xs.append(p['psd'][p['good']][:, idx])
        segs.append(p['seg'][p['good']] + 10000 * i)
    good_ch = np.array([all(p['good_ch'][p['ch'].index(n)] for p in parts) for n in ch])
    return (np.concatenate(Xs), np.concatenate(segs), ch, good_ch,
            sum(len(p['good']) for p in parts), parts[0]['rec'])


def session_spectra(raw, rng):
    """{cond: dict(m, lo, hi (ch,f) dB, n, total, ch, good_ch, rec)}; absent -> None."""
    out = {}
    for key, _, keys, _, _ in CONDS:
        got = cond_trials(raw, keys)
        if got is None:
            out[key] = None
            continue
        X, seg, ch, good_ch, total, rec = got
        d = dict(n=len(X), total=total, ch=ch, good_ch=good_ch, rec=rec)
        if len(X) >= 2:
            W = ga.boot_weights(seg, rng, n_boot=N_BOOT)
            B = np.einsum('bn,ncf->bcf', W, X)
            lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
            d.update(m=10 * np.log10(X.mean(0)), lo=10 * np.log10(lo), hi=10 * np.log10(hi))
        elif len(X) == 1:
            d.update(m=10 * np.log10(X[0]), lo=None, hi=None)
        out[key] = d
    return out


# ---------------------------------------------------------------------------
# head layout from the 10-20 names (rows front to back; never overlapping)
# ---------------------------------------------------------------------------
ROW_OF = {'FP': 0, 'AF': 1, 'F': 2, 'FC': 3, 'FT': 3, 'C': 4, 'T': 4,
          'CP': 5, 'TP': 5, 'P': 6, 'PO': 7, 'O': 8, 'I': 8}
OLD_T = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}


def grid_pos(names):
    """{name: (x units, row)}: x = 0 midline, odd numbers left, even right."""
    out = {}
    for n in names:
        m = re.fullmatch(r'([A-Za-z]+?)(z|Z|\d+)', OLD_T.get(n, n))
        if not m or m.group(1).upper() not in ROW_OF:
            continue
        pre, num = m.group(1).upper(), m.group(2)
        if num.lower() == 'z':
            x = 0.0
        else:
            k = int(num)
            x = -(k + 1) / 2 if k % 2 else k / 2
        out[n] = (x, ROW_OF[pre])
    return out


def channel_order(names):
    """Front to back, left to right (Fp1 ... O2); unknown names last."""
    g = grid_pos(names)
    return sorted((n for n in names if n in g), key=lambda n: (g[n][1], g[n][0])) + \
        [n for n in names if n not in g]


# ---------------------------------------------------------------------------
# figures (all SLIDE_W x SLIDE_H, title inside the figure)
# ---------------------------------------------------------------------------
def _logx(ax, lo, hi, labels=True, ticks=(1, 2, 4, 8, 13, 30, 45, 80)):
    ax.set_xscale('log')
    ax.set_xlim(lo, hi)
    t = [x for x in ticks if lo <= x <= hi]
    ax.set_xticks(t)
    ax.set_xticklabels([str(x) for x in t] if labels else [])
    ax.minorticks_off()


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)


def _cond(key):
    return next(c for c in CONDS if c[0] == key)


def _draw_psd(ax, S, n, freqs, band=True, lw=1.5):
    m = ga._fmask(freqs, *PSD_HZ)
    f = freqs.astype(float)
    for key, _, _, col, ls in CONDS:
        d = S.get(key)
        if d is None or 'm' not in d or n not in d['ch']:
            continue
        j = d['ch'].index(n)
        if band and d['lo'] is not None:
            ax.fill_between(f[m], ga._gap(f, d['lo'][j])[m], ga._gap(f, d['hi'][j])[m],
                            color=col, alpha=0.15, lw=0)
        ax.plot(f[m], ga._gap(f, d['m'][j])[m], color=col, lw=lw, ls=ls)


def _is_bad(S, n):
    return any(d is not None and n in d['ch'] and not d['good_ch'][d['ch'].index(n)]
               for d in S.values())


def _ylim(spectra, names, freqs):
    m = ga._fmask(freqs, *PSD_HZ)
    v = [d['m'][d['ch'].index(n)][m] for S in spectra for d in S.values()
         if d is not None and 'm' in d for n in names if n in d['ch']]
    if not v:
        return None
    v = np.concatenate(v)
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [0.5, 99.8])
    pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def _legend_handles(spectra):
    present = [k for k, *_ in CONDS if any(S.get(k) for S in spectra)]
    return ([Line2D([], [], color=_cond(k)[3], ls=_cond(k)[4], lw=2.4) for k in present],
            [_cond(k)[1] for k in present])


def _title(fig, text):
    fig.suptitle(text, x=0.012, ha='left', fontsize=17, fontweight='bold', color=INK)


def fig_overview(sub, s, S, freqs, names):
    """Every electrode's spectrum on a 10-20 grid (front at the top)."""
    g = grid_pos(names)
    rows = sorted({r for _, r in g.values()})
    rix = {r: i for i, r in enumerate(rows)}
    umax = max([abs(x) for x, _ in g.values()] + [1])
    top, bottom = 0.90, 0.025
    pitch = (top - bottom) / max(len(rows), 1)
    h = 0.80 * pitch
    # boxes stay inside x 0.01-0.78; the key and legend use x > 0.82
    unit = min(0.092, 0.77 / (2 * (umax + 0.42)))
    w = 0.84 * unit
    cx = 0.395
    lim = _ylim([S], names, freqs)
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
        _title(fig, f'{sub} · {s} · every electrode, power spectrum 1–80 Hz')
        bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
        bg.axis('off')
        from matplotlib.patches import Ellipse
        bg.add_patch(Ellipse((cx, (top + bottom) / 2), 2 * (umax + 0.5) * unit,
                             top - bottom + 0.03, fill=False, color='#E5E7EB', lw=1.2))
        for n, (x, r) in g.items():
            y0 = top - (rix[r] + 1) * pitch + (pitch - h) / 2
            ax = fig.add_axes([cx + x * unit - w / 2, y0, w, h])
            ax.patch.set_alpha(0)
            _draw_psd(ax, S, n, freqs, band=False, lw=1.0)
            _logx(ax, *PSD_HZ, labels=False)
            if lim:
                ax.set_ylim(lim)
            ax.set_yticklabels([])
            ax.tick_params(length=1.5)
            bad = _is_bad(S, n)
            ax.text(0.98, 0.96, n + (' bad' if bad else ''), transform=ax.transAxes,
                    ha='right', va='top', fontsize=9.5, fontweight='bold',
                    color=BAD if bad else INK)
            _style(ax)
        # key: the axes of every box, with labels
        ex = 'Cz' if 'Cz' in g else next(iter(g), None)
        k = fig.add_axes([0.855, 0.10, 0.13, 0.30])
        if ex:
            _draw_psd(k, S, ex, freqs, band=False, lw=1.1)
        _logx(k, *PSD_HZ, ticks=(1, 4, 13, 30, 80))
        if lim:
            k.set_ylim(lim)
        k.set_xlabel('Hz', fontsize=10)
        k.set_ylabel('dB re 1 µV²/Hz', fontsize=10)
        k.tick_params(labelsize=9)
        k.set_title(f'axes of every box ({ex})', fontsize=10, color=MUTED)
        _style(k)
        hd, lb = _legend_handles([S])
        fig.legend(hd, lb, loc='upper right', bbox_to_anchor=(0.99, 0.88), frameon=False,
                   fontsize=12)
    return fig


def fig_channel(sub, n, D, freqs, sessions):
    spectra = [D[s]['spec'] for s in sessions]
    lim = _ylim(spectra, [n], freqs)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(sessions), figsize=(SLIDE_W, SLIDE_H), sharey=True,
                                 squeeze=False, layout='constrained')
        _title(fig, f'{sub} · {n} · power spectrum per session')
        for ax, s in zip(axes[0], sessions):
            S = D[s]['spec']
            if not any(d is not None and n in d['ch'] for d in S.values()):
                ax.text(0.5, 0.5, 'electrode not in\nthis recording', ha='center',
                        va='center', transform=ax.transAxes, color=MUTED)
            _draw_psd(ax, S, n, freqs)
            _logx(ax, *PSD_HZ)
            if lim:
                ax.set_ylim(lim)
            _style(ax)
            ax.set_xlabel('Frequency (Hz)')
            bad = _is_bad(S, n)
            miss = [c[1] for c in CONDS if S.get(c[0]) is None]
            ax.set_title(s + ('  ·  bad electrode' if bad else ''), fontsize=15,
                         fontweight='bold', color=BAD if bad else INK)
            if miss:                    # lower left is empty: spectra fall to the right
                ax.text(0.02, 0.02, 'not recorded: ' + ', '.join(miss), transform=ax.transAxes,
                        ha='left', va='bottom', fontsize=11, color=MUTED)
        axes[0][0].set_ylabel('Power (dB re 1 µV²/Hz)')
        hd, lb = _legend_handles(spectra)
        fig.legend(hd, lb, loc='outside lower center', ncol=len(hd), frameon=False, fontsize=13)
    return fig


def spec_blocks(raw, keys, n):
    """[(t minutes (n,), Z (n,f) dB, good (n,))] per block, time from block start."""
    out = []
    for k in keys:
        p = raw.get(k)
        if p is None or n not in p['ch']:
            continue
        j = p['ch'].index(n)
        for sg in np.unique(p['seg']):
            m = p['seg'] == sg
            order = np.argsort(p['time'][m])
            t = p['time'][m][order]
            out.append(((t - t[0]) / 60.0, 10 * np.log10(p['psd'][m][order][:, j]),
                        p['good'][m][order]))
    return out


def fig_spectrogram(sub, n, D, freqs, sessions):
    fm = (freqs >= SPEC_HZ[0]) & (freqs <= SPEC_HZ[1])
    f = freqs[fm]
    fedge = np.concatenate([f - 0.5, [f[-1] + 0.5]])
    step = ga.TRIAL_S / 60.0
    gap = 0.4                                          # minutes between two blocks
    data, vals, dur = {}, [], {k: 0.5 for k in SPEC_CONDS}
    for s in sessions:
        raw = D[s]['raw']
        for k in SPEC_CONDS:
            keys = _cond(k)[2]
            blocks = spec_blocks(raw, keys, n)
            if not blocks:
                data[(s, k)] = None
                continue
            c = next(raw[x] for x in keys if x in raw)
            data[(s, k)] = (blocks, bool(c['good_ch'][c['ch'].index(n)]))
            span = sum(b[0][-1] + step for b in blocks) + gap * (len(blocks) - 1)
            dur[k] = max(dur[k], span)
            for t, Z, gd in blocks:
                if gd.any():
                    vals.append(Z[gd][:, fm].ravel())
    vlim = (None, None)
    if vals:
        v = np.concatenate(vals)
        vlim = tuple(np.percentile(v[np.isfinite(v)], [2, 98]))
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad('#D1D5DB')
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), layout='constrained')
        _title(fig, f'{sub} · {n} · spectrograms, rest and meditation  '
                    '(grey = rejected trial)')
        gs = fig.add_gridspec(len(sessions), len(SPEC_CONDS),
                              width_ratios=[dur[k] for k in SPEC_CONDS])
        im, axes = None, []
        for i, s in enumerate(sessions):
            for jj, k in enumerate(SPEC_CONDS):
                ax = fig.add_subplot(gs[i, jj])
                axes.append(ax)
                got = data[(s, k)]
                if got is None:
                    ax.text(0.5, 0.5, 'not recorded', ha='center', va='center',
                            transform=ax.transAxes, color=MUTED)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_color('#E5E7EB')
                else:
                    blocks, good_ch = got
                    off = 0.0
                    for b, (t, Z, gd) in enumerate(blocks):
                        Zp = np.where(gd[:, None], Z[:, fm], np.nan)
                        tedge = np.concatenate([t - step / 2, [t[-1] + step / 2]]) + off + step / 2
                        im = ax.pcolormesh(tedge, fedge, Zp.T, cmap=cmap, vmin=vlim[0],
                                           vmax=vlim[1], shading='flat', rasterized=True)
                        if b:
                            ax.axvline(off - gap / 2, color='white', lw=2.5)
                        off = tedge[-1] + gap
                    ax.set_xlim(0, dur[k])
                    ax.set_ylim(*SPEC_HZ)
                    ax.set_yticks([4, 8, 13, 30, 45])
                    if not good_ch:
                        for sp in ax.spines.values():
                            sp.set_color(BAD)
                            sp.set_linewidth(2)
                if i == 0:
                    ax.set_title(_cond(k)[1], fontsize=14, fontweight='bold')
                if jj == 0:
                    bad = _is_bad(D[s]['spec'], n)
                    ax.set_ylabel(f'{s}' + (' · bad' if bad else '') + '\nHz', fontsize=12,
                                  color=BAD if bad else INK)
                if i == len(sessions) - 1:
                    ax.set_xlabel('minutes from block start')
                ax.tick_params(labelsize=10, length=2)
        if im is not None:
            cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01, aspect=30)
            cb.set_label('Power (dB re 1 µV²/Hz)')
    return fig


# ---------------------------------------------------------------------------
# slides
# ---------------------------------------------------------------------------
def slide_plan(subjects):
    """subjects: [(sub, sessions, names, D)] -> ordered slide specs."""
    subs = [x[0] for x in subjects]
    P = [dict(kind='title', tag='title', title='Preliminary EEG look',
              note=f'{", ".join(subs)} · made {datetime.date.today():%Y-%m-%d} · '
                   'raw power, no 1/f removal')]
    for sub, sessions, names, D in subjects:
        P.append(dict(kind='divider', sub=sub, tag='divider', title=sub,
                      note=', '.join(sessions)))
        P.append(dict(kind='table', sub=sub, tag='trials', sessions=sessions, D=D,
                      title=f'{sub} · trials kept and bad electrodes'))
        for s in sessions:
            P.append(dict(kind='fig', sub=sub, tag=f'overview_{s}',
                          text=f'{sub} · {s} · head layout of {len(names)} electrodes · '
                               'PSD 1–80 Hz per electrode, conditions overlaid',
                          note='Each box: one electrode, 1–80 Hz, one line per condition '
                               '(mean over accepted trials). Same y axis in every box. '
                               'Red label = electrode flagged bad.'))
        for n in names:
            P.append(dict(kind='fig', sub=sub, tag=f'psd_{n}',
                          text=f'{sub} · {n} · PSD 1–80 Hz · panels {" | ".join(sessions)} · '
                               'lines: ' + ', '.join(c[1] for c in CONDS),
                          note='Mean over accepted trials; shaded = 95% moving-block bootstrap '
                               'interval of the mean. Same y axis across sessions.'))
        for n in names:
            P.append(dict(kind='fig', sub=sub, tag=f'spec_{n}',
                          text=f'{sub} · {n} · spectrograms 1–45 Hz · rows '
                               f'{", ".join(sessions)} · columns Rest EO | Rest EC | Meditation',
                          note='Every 2.5 s trial at its time in the block. Grey = rejected '
                               'trial. One colour scale on this slide.'))
    return P


def _trial_rows(sessions, D):
    rows = [('Condition', *sessions)]
    for key, name, *_ in CONDS:
        cells = []
        for s in sessions:
            d = D[s]['spec'].get(key)
            if d is None:
                cells.append('not recorded')
            else:
                pct = 100 * d['n'] / d['total'] if d['total'] else 0
                cells.append(f'{d["n"]} / {d["total"]} ({pct:.0f}%)'
                             + (' · separate file' if d['rec'] == 'eproj' else ''))
        rows.append((name, *cells))
    rows.append(('Bad electrodes', *[
        ', '.join(sorted({n for d in D[s]['spec'].values() if d
                          for n, g in zip(d['ch'], d['good_ch']) if not g})) or 'none'
        for s in sessions]))
    return rows


def make_template(path, plan):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.enum.dml import MSO_LINE_DASH_STYLE

    def rgb(h):
        return RGBColor.from_string(h.lstrip('#'))

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    def text(slide, x, y, w, h, s, size, color=INK, bold=False):
        tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        tf.word_wrap = True
        r = tf.paragraphs[0].add_run()
        r.text = s
        r.font.size, r.font.bold, r.font.color.rgb = Pt(size), bold, rgb(color)

    for p in plan:
        sl = prs.slides.add_slide(blank)
        if p['kind'] in ('title', 'divider'):
            big = 44 if p['kind'] == 'title' else 54
            text(sl, 0.9, 2.7, 11.5, 1.3, p['title'], big, bold=True)
            text(sl, 0.9, 4.1, 11.5, 0.8, p['note'], 20, MUTED)
            continue
        if p['kind'] == 'table':
            text(sl, 0.5, 0.3, 12.3, 0.7, p['title'], 26, bold=True)
            rows = _trial_rows(p['sessions'], p['D'])
            tbl = sl.shapes.add_table(len(rows), len(rows[0]), Inches(0.5), Inches(1.3),
                                      Inches(12.3), Inches(0.55 * len(rows))).table
            for i, r in enumerate(rows):
                for j, v in enumerate(r):
                    c = tbl.cell(i, j)
                    c.text = str(v)
                    for par in c.text_frame.paragraphs:
                        for run in par.runs:
                            run.font.size = Pt(15)
                            run.font.bold = i == 0 or j == 0
            sl.notes_slide.notes_text_frame.text = (
                'Accepted / all 2.5 s trials after the gamma-pipeline rejection (RMS, 6 SD '
                'spectral outliers, bad electrodes). WM 2-back = visual + auditory 2-back.')
            continue
        box = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
        box.name = f'fig:{p["sub"]}|{p["tag"]}'
        box.fill.solid()
        box.fill.fore_color.rgb = rgb('#F3F4F6')
        box.line.color.rgb = rgb('#9CA3AF')
        box.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        tf = box.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = True
        para = tf.paragraphs[0]
        para.alignment = PP_ALIGN.CENTER
        r = para.add_run()
        r.text = 'FIGURE: ' + p['text']
        r.font.size, r.font.color.rgb = Pt(20), rgb(MUTED)
        sl.notes_slide.notes_text_frame.text = f'{p["sub"]} | {p["tag"]}\n{p["note"]}'
    prs.save(op.check_path(path))


def fill(template, out_path, images):
    """Replace every 'fig:<sub>|<tag>' placeholder with its image, fitted to the box."""
    from pptx import Presentation
    from PIL import Image
    prs = Presentation(template)
    done, missing = 0, []
    for sl in prs.slides:
        for shp in list(sl.shapes):
            if not shp.name.startswith('fig:'):
                continue
            key = shp.name[4:]
            img = images.get(key)
            if not img:
                missing.append(key)
                continue
            with Image.open(img) as im:
                iw, ih = im.size
            L, T, W, H = shp.left, shp.top, shp.width, shp.height
            sc = min(W / iw, H / ih)
            w, h = int(iw * sc), int(ih * sc)
            pic = sl.shapes.add_picture(img, L + (W - w) // 2, T + (H - h) // 2, w, h)
            pic.name = f'img:{key}'
            shp._element.getparent().remove(shp._element)
            done += 1
    prs.save(op.check_path(out_path))
    return done, missing


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _sessions(sub_dir):
    if not os.path.isdir(sub_dir):
        return []
    out = []
    for d in sorted(os.listdir(sub_dir)):
        g = os.path.join(sub_dir, d, 'gamma')
        if re.fullmatch(r'ses-\d+', d) and os.path.isdir(g) and \
                any(f.startswith('trials_') and f.endswith('.npz') for f in os.listdir(g)):
            out.append(d)
    return out


def _read_from_checkpoints(sub_dir, sub, want):
    sessions = [s for s in ga._sessions(sub_dir) if not want or s in want]
    if not sessions:
        print(f'[slides] {sub}: no ses-NN folder with preprocessed_raw.fif in {sub_dir}.')
        return None
    print(f'[slides] {sub}: reading the preprocessed checkpoints directly (no gamma step; '
          'markers as stored in the checkpoint; nothing written to the session folders)')
    D, freqs, names = {}, None, []
    for i, s in enumerate(sessions):
        print(f'[slides] {sub} {s}: cutting trials and checking artefacts ...')
        raw, f = load_from_checkpoint(os.path.join(sub_dir, s))
        if not raw:
            print(f'[slides] {sub} {s}: nothing usable; left out.')
            continue
        freqs = f
        spec = session_spectra(raw, np.random.default_rng([ga.SEED, i]))
        nm = next(iter(raw.values()))['ch']
        D[s] = dict(raw=raw, spec=spec, names=nm)
        names += [n for n in nm if n not in names]
        _report(sub, s, spec)
    if not D:
        return None
    return sub, list(D), channel_order(names), D, freqs


def _report(sub, s, spec):
    for key, name, *_ in CONDS:
        d = spec[key]
        print(f'[slides] {sub} {s} {name}: ' + ('not recorded' if d is None else
              f'{d["n"]}/{d["total"]} trials kept'
              + (' (separate recording)' if d['rec'] == 'eproj' else '')))
    bad = sorted({n for d in spec.values() if d for n, g in zip(d['ch'], d['good_ch']) if not g})
    print(f'[slides] {sub} {s} bad electrodes: {", ".join(bad) or "none"}')


def _read_subject(results_dir, sub, want, from_checkpoint=False):
    sub_dir = os.path.join(results_dir, sub)
    if not os.path.isdir(sub_dir):
        print(f'[slides] {sub}: folder not found: {sub_dir}. Left out of the deck.')
        return None
    if from_checkpoint:
        return _read_from_checkpoints(sub_dir, sub, want)
    # sessions with a preprocessed checkpoint but no gamma trials yet: make the
    # trials first (stage 1 only; sessions that already have them are not redone)
    todo = [s for s in ga._sessions(sub_dir) if s not in _sessions(sub_dir)
            and (not want or s in want)]
    for s in todo:
        print(f'[slides] {sub} {s}: no gamma trials yet -> running gamma stage 1 '
              '(trial spectra + rejection; preprocessing and ICA are not redone) ...')
        try:
            ga.stage1(sub_dir, sub, s)
        except SystemExit as e:
            print(f'[slides] {sub} {s}: gamma stage 1 stopped: {e}')
    have = _sessions(sub_dir)
    sessions = have if not want else [s for s in sorted(want) if s in have]
    for s in (want or []):
        if s not in have:
            print(f'[slides] {sub} {s}: no gamma trial files; skipped.')
    if not sessions:
        print(f'[slides] {sub}: no gamma trial files could be made in {sub_dir} '
              '(see the [gamma] lines above). Left out of the deck.')
        return None
    D, freqs, names = {}, None, []
    for i, s in enumerate(sessions):
        raw, freqs = load(os.path.join(sub_dir, s))
        spec = session_spectra(raw, np.random.default_rng([ga.SEED, i]))
        nm = next(iter(raw.values()))['ch']
        D[s] = dict(raw=raw, spec=spec, names=nm)
        names += [n for n in nm if n not in names]
        _report(sub, s, spec)
    return sub, sessions, channel_order(names), D, freqs


def _out_dir(results_dir, subjects):
    """One participant: its own analyses folder. Several: <results>\\group_analyses."""
    if len(subjects) == 1:
        sub, sessions = subjects[0][:2]
        return op.new_dir(os.path.join(results_dir, sub), 'prelim', sub, sessions)
    folder, _ = op.ANALYSES['prelim']
    tag = '_'.join(s[0] for s in subjects)        # sessions are listed in ABOUT.txt
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    base = os.path.join(results_dir, 'group_analyses', folder, f'{tag}_{stamp}')
    out, k = base, 2
    while os.path.exists(out):
        out, k = f'{base}_{k}', k + 1
    os.makedirs(out)
    return out, f'{tag}_'


def _about(out, results_dir, subjects, notes):
    if len(subjects) == 1:
        sub, sessions = subjects[0][:2]
        op.write_about(out, 'prelim', sub, sessions, os.path.join(results_dir, sub), notes=notes)
        return
    folder, desc = op.ANALYSES['prelim']
    lines = [f'Participants: {", ".join(s[0] for s in subjects)} (in this order in the deck)',
             f'Analysis    : {folder}', f'What        : {desc}',
             f'Made        : {datetime.datetime.now():%Y-%m-%d %H:%M}', '', 'Built from:']
    for i, (sub, sessions, *_) in enumerate(subjects):
        lines.insert(1 + i, f'  {sub}: {", ".join(sessions)}')
    for sub, sessions, *_ in subjects:
        for s in sessions:
            lines.append(f'  {sub} {s}: {os.path.join(results_dir, sub, s, "gamma")}')
    with open(os.path.join(out, 'ABOUT.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines + [''] + list(notes)) + '\n')


def build(results_dir, subs, want=None, skeleton=False, template=None, from_checkpoint=False):
    if isinstance(subs, str):
        subs = [subs]
    subjects = [x for x in (_read_subject(results_dir, s, want, from_checkpoint)
                            for s in subs) if x]
    if not subjects:
        print('[slides] nothing to show.')
        return None
    out, prefix = _out_dir(results_dir, subjects)
    plan = slide_plan([x[:4] for x in subjects])
    tpl = op.check_path(os.path.join(out, f'{prefix}preliminary_slides_TEMPLATE.pptx'))
    if template:
        import shutil
        shutil.copyfile(template, tpl)
        print(f'[slides] template: copied from {template}')
    else:
        make_template(tpl, plan)
        print(f'[slides] template: {tpl}')
    if skeleton:
        _about(out, results_dir, subjects, ['Template only (--skeleton): placeholders, no figures.'])
        return out

    fdir = os.path.join(out, 'figures')
    os.makedirs(fdir)
    images = {}

    def save(fig, sub, label, tag):
        p = op.check_path(os.path.join(fdir, f'{sub}_{label}_{tag}.png'))
        fig.savefig(p, dpi=DPI, facecolor='white')
        plt.close(fig)
        images[f'{sub}|{tag}'] = p

    for sub, sessions, names, D, freqs in subjects:
        lab = op.session_label(sessions)
        for s in sessions:
            nm = [n for n in names if n in D[s]['names']]
            save(fig_overview(sub, s, D[s]['spec'], freqs, nm), sub, s, f'overview_{s}')
        for n in names:
            save(fig_channel(sub, n, D, freqs, sessions), sub, lab, f'psd_{n}')
        for n in names:
            save(fig_spectrogram(sub, n, D, freqs, sessions), sub, lab, f'spec_{n}')
        print(f'[slides] {sub}: {len(sessions)} overviews, {len(names)} PSD and '
              f'{len(names)} spectrogram slides')

    deck = os.path.join(out, f'{prefix}preliminary_slides.pptx')
    done, missing = fill(tpl, deck, images)
    print(f'[slides] filled {done} placeholders'
          + (f'; no figure for: {", ".join(missing)}' if missing else ''))
    _about(out, results_dir, subjects, [
        'Source: <sub>\\<ses>\\gamma\\trials_*.npz (accepted trials of the gamma pipeline).',
        f'Open {os.path.basename(deck)}. The _TEMPLATE.pptx holds the empty placeholders; '
        'figures\\ holds every slide image as PNG.'])
    print(f'[slides] wrote {out}\n[slides] open: {deck}')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('subjects', nargs='+', help='participants, in deck order')
    ap.add_argument('--ses', nargs='+')
    ap.add_argument('--skeleton', action='store_true', help='template with placeholders only')
    ap.add_argument('--template', help='fill this .pptx template instead of making one')
    ap.add_argument('--no-gamma', action='store_true',
                    help='skip the gamma step: cut trials straight from preprocessed_raw.fif '
                         '(checkpoint markers), in memory, nothing written to session folders')
    a = ap.parse_args()
    build(cfg.RESULTS_DIR, a.subjects, a.ses, a.skeleton, a.template, a.no_gamma)


if __name__ == '__main__':
    main()
