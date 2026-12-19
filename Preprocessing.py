"""
Preprocessing.py — filter, reference, remove artifacts.

Order, and why:
  1. Notch 50, 100 Hz   India's mains and its harmonic (cfg.NOTCH)
  2. Band-pass 0.5-100  drift out; wide enough for gamma (cfg.L_FREQ, H_FREQ)
  3. Bad channels        flat or noisy (robust z of log-variance), interpolated
                         BEFORE referencing so they cannot spread
  4. Average reference   removes the single-earlobe asymmetry and the muscle
                         that entered every channel through that reference
  5. ICA + ICLabel       blink and muscle components removed

ICA is fitted on a 1 Hz high-passed COPY, because ICA separates sources
better without low-frequency drift, then the weights are applied to the
0.5 Hz data, so nothing below 1 Hz is lost from the analysed signal.

Operates on data already in memory; writes nothing on its own.
"""

import numpy as np
import mne
from mne.preprocessing import ICA

import config_analysis as cfg

try:
    from mne_icalabel import label_components
    _HAVE_ICLABEL = True
except Exception:
    _HAVE_ICLABEL = False


def preprocess(raw, do_ica=True, verbose=True):
    raw = raw.copy()

    if cfg.SFREQ and abs(raw.info['sfreq'] - cfg.SFREQ) > 1:
        raw.resample(cfg.SFREQ, verbose='error')

    raw.notch_filter(freqs=cfg.NOTCH, fir_design='firwin', verbose='error')
    raw.filter(l_freq=cfg.L_FREQ, h_freq=cfg.H_FREQ, fir_design='firwin',
               verbose='error')

    # Bad channels are found and fixed BEFORE the average reference, so a
    # noisy channel cannot leak into every other channel through the average.
    bads = _find_bad_channels(raw, verbose=verbose)
    raw.info['temp'] = {'bad_channels': list(bads),
                        'bad_channels_dropped': []}
    if bads:
        n_eeg = len(mne.pick_types(raw.info, eeg=True, exclude=[]))
        if len(bads) > 0.2 * n_eeg:
            print(f'[preproc] WARNING: {len(bads)} of {n_eeg} channels are '
                  f'bad; interpolation is unreliable when this many are '
                  f'missing. Inspect this recording by eye.')
        raw.info['bads'] = list(bads)
        if cfg.INTERPOLATE_BADS:
            # Interpolation needs electrode positions; a bad channel with
            # none cannot be rebuilt, so it is dropped instead.
            no_pos = [ch for ch in bads if not _has_position(raw, ch)]
            if no_pos:
                print(f'[preproc] no position for {no_pos}; dropped, '
                      f'not interpolated.')
                raw.drop_channels(no_pos)
                raw.info['temp']['bad_channels_dropped'] = no_pos
            if raw.info['bads']:
                raw.info['temp']['n_interpolated'] = len(raw.info['bads'])
                raw.interpolate_bads(reset_bads=True, verbose='error')
        # If not interpolating, the channels stay marked bad: MNE leaves
        # them out of the average reference, ICA and the spectra.

    raw.set_eeg_reference(cfg.REFERENCE, verbose='error')

    if do_ica:
        raw = _run_ica(raw, verbose=verbose)
    return raw


def _find_bad_channels(raw, verbose=True):
    """Flag flat and noisy EEG channels.

    Flat:  variance below one-millionth of the median channel's variance
           (disconnected or dead electrode).
    Noisy: robust z-score of log-variance beyond BAD_CHANNEL_SD. The z-score
           uses the median and MAD, not the mean and SD, so several bad
           channels cannot inflate the spread and hide one another. Log
           variance makes the test symmetric, so it catches channels that
           are abnormally quiet as well as abnormally loud.
    """
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    names = [raw.ch_names[p] for p in picks]
    var = np.var(raw.get_data(picks=picks), axis=1)

    flat = var <= 1e-6 * np.median(var)
    logv = np.log10(np.where(flat, np.nan, var))
    med = np.nanmedian(logv)
    mad = np.nanmedian(np.abs(logv - med))
    if mad > 0:
        z = 0.6745 * (logv - med) / mad
        noisy = np.abs(z) > cfg.BAD_CHANNEL_SD     # nan (flat) -> False
    else:
        z = np.zeros_like(logv)
        noisy = np.zeros(len(names), dtype=bool)

    flat_chs = [n for n, f in zip(names, flat) if f]
    noisy_chs = [n for n, b in zip(names, noisy) if b]
    if verbose:
        print(f'[preproc] flat channels: {flat_chs or "none"}')
        print(f'[preproc] noisy channels (|robust z| > '
              f'{cfg.BAD_CHANNEL_SD}): '
              + (', '.join(f'{n} (z={z[names.index(n)]:+.1f})'
                           for n in noisy_chs) or 'none'))
    return flat_chs + noisy_chs


def _ica_rank(raw, n_interpolated):
    """The smaller of the rank we expect from the processing steps and the
    rank MNE estimates numerically, so neither alone can overshoot."""
    n = len(mne.pick_types(raw.info, eeg=True))
    expected = n - n_interpolated - (1 if cfg.REFERENCE == 'average' else 0)
    try:
        est = mne.compute_rank(raw, rank=None, tol=1e-4, tol_kind='relative',
                               verbose='error')['eeg']
    except Exception:
        est = expected
    return int(max(2, min(expected, est)))


def _has_position(raw, ch):
    loc = raw.info['chs'][raw.ch_names.index(ch)]['loc'][:3]
    return bool(np.all(np.isfinite(loc)) and np.any(loc != 0))


def _run_ica(raw, verbose=True):
    if not _HAVE_ICLABEL:
        print('[preproc] mne_icalabel not installed; skipping ICA. '
              'Install with: pip install mne-icalabel')
        return raw

    # Fit on a 1 Hz-filtered copy, apply weights to the 0.5 Hz data.
    raw_ica = raw.copy().filter(l_freq=cfg.ICA_HIGHPASS, h_freq=None,
                                fir_design='firwin', verbose='error')
    # Each interpolated channel is a mix of its neighbours and the average
    # reference removes one more dimension, so the data have fewer independent
    # sources than channels. Asking ICA for more components than that rank
    # makes it split noise into spurious components.
    n_comp = _ica_rank(raw_ica, (raw.info.get('temp') or {}).get('n_interpolated', 0))
    if verbose:
        print(f'[preproc] ICA components: {n_comp} (data rank)')
    ica = ICA(n_components=n_comp, random_state=42, max_iter='auto',
              method=cfg.ICA_METHOD, fit_params=dict(extended=True),
              verbose='error')
    ica.fit(raw_ica)

    labels = label_components(raw_ica, ica, method='iclabel')['labels']
    exclude = [i for i, lab in enumerate(labels) if lab in cfg.ICA_EXCLUDE]
    if verbose:
        from collections import Counter
        print(f'[preproc] ICA labels: {dict(Counter(labels))}')
        print(f'[preproc] removing {len(exclude)} components: '
              f'{[labels[i] for i in exclude]}')

    out = raw.copy()
    ica.apply(out, exclude=exclude, verbose='error')
    temp = dict(out.info.get('temp') or {})
    temp.update({'ica_excluded': exclude, 'ica_labels': labels,
                 'ica_n_components': n_comp})
    out.info['temp'] = temp
    return out
