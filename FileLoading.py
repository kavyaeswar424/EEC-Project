"""
FileLoading.py — read a recording into an MNE Raw with markers attached.

Handles XDF (from LabRecorder), and .set / .fif if you have them. The XDF
path picks the PsychoPy marker stream even when the amplifier also publishes
an empty one, renames lowercase channels to standard 10-20, and sets the
montage so later topographies work.

Reads code and data files from disk; sends nothing anywhere.
"""

import os
import numpy as np
import mne

import config_analysis as cfg


def _pick_streams(streams):
    """From all XDF streams, return (eeg_stream, marker_stream).

    The amplifier can publish an empty marker stream of its own, so the
    marker stream is chosen as the one with the most samples, preferring a
    name containing 'psychopy'. The EEG stream is the one typed 'EEG'.
    """
    eeg = None
    markers = []
    for s in streams:
        stype = (s['info']['type'][0] or '').lower()
        if stype == 'eeg':
            eeg = s
        elif stype == 'markers' or (s['info']['channel_format'][0] == 'string'):
            if len(s['time_stamps']):
                markers.append(s)
    if eeg is None:
        raise ValueError('No EEG stream found in the XDF.')
    if not markers:
        raise ValueError('No non-empty marker stream found in the XDF.')
    markers.sort(key=lambda s: (
        'psychopy' not in (s['info']['name'][0] or '').lower(),
        -len(s['time_stamps'])))
    return eeg, markers[0]


def marker_onsets(eeg_ts, mrk_ts, fs):
    """Marker times (s on the data's own time axis, sample index / fs).

    Each marker is placed at the EEG sample that was recorded at that moment,
    read from the EEG stream's own time stamps. The amplifier clock differs
    slightly from the computer clock that stamps the markers (PAC003: 499.54-
    499.79 samples per computer-second instead of 500), so counting
    'seconds since the first sample' at the nominal rate drifts: up to 5 s
    late by the end of a 94-min session, and late markers fall off the end.
    Inside the recording: interpolated on the time stamps (also handles
    gaps). Outside it: extrapolated at the effective rate.
    Returns (onsets, one-line description of the correction)."""
    ts = np.asarray(eeg_ts, float)
    m = np.asarray(mrk_ts, float)
    n = len(ts)
    eff = (n - 1) / (ts[-1] - ts[0]) if n > 1 else fs
    idx = np.interp(m, ts, np.arange(n, dtype=float))
    lo, hi = m < ts[0], m > ts[-1]
    idx[lo] = (m[lo] - ts[0]) * eff
    idx[hi] = (n - 1) + (m[hi] - ts[-1]) * eff
    onsets = idx / fs
    naive = m - ts[0]
    shift = float(np.max(np.abs(naive - onsets))) if len(m) else 0.0
    note = (f'markers aligned to EEG time stamps (effective rate {eff:.4f} Hz, '
            f'nominal {fs:g}; largest correction {shift:.2f} s)')
    return onsets, note


def xdf_annotations(path, raw):
    """Annotations for raw (an already-loaded/preprocessed copy of this
    recording), with markers aligned as in marker_onsets. Used to fix the
    markers of a saved checkpoint without redoing preprocessing."""
    import pyxdf
    streams, _ = pyxdf.load_xdf(path)
    eeg, mrk = _pick_streams(streams)
    fs = float(eeg['info']['nominal_srate'][0]) or cfg.SFREQ
    onsets, note = marker_onsets(eeg['time_stamps'], mrk['time_stamps'], fs)
    desc = [x[0] for x in mrk['time_series']]
    keep = (onsets >= 0) & (onsets <= raw.times[-1])
    ann = mne.Annotations(onset=onsets[keep], duration=np.zeros(int(keep.sum())),
                          description=[d for d, k in zip(desc, keep) if k])
    dropped = int((~keep).sum())
    return ann, note + (f'; {dropped} marker(s) outside the data dropped' if dropped else '')


def load_xdf(path):
    import pyxdf
    streams, _header = pyxdf.load_xdf(path)
    eeg, mrk = _pick_streams(streams)

    data = np.asarray(eeg['time_series'], dtype=float).T
    chans = eeg['info']['desc'][0]['channels'][0]['channel']
    channels = [ch['label'][0] for ch in chans]
    fs = float(eeg['info']['nominal_srate'][0]) or cfg.SFREQ

    scale, unit_note = _volt_scale(chans, data)
    data = data * scale

    info = mne.create_info(ch_names=channels, sfreq=fs, ch_types='eeg')
    raw = mne.io.RawArray(data, info, verbose='error')

    onsets, align = marker_onsets(eeg['time_stamps'], mrk['time_stamps'], fs)
    raw.info['description'] = (unit_note + ' | ' + align) if unit_note else align
    descriptions = [x[0] for x in mrk['time_series']]
    outside = (onsets < 0) | (onsets > raw.times[-1])
    if outside.any():
        from collections import Counter
        c = Counter(d for d, o in zip(descriptions, outside) if o)
        print(f'[load] WARNING: {int(outside.sum())} marker(s) fall outside the EEG '
              f'recording and are dropped (EEG started late or stopped early): '
              + ', '.join(f'{n} x{k}' for n, k in c.most_common(6))
              + (' ...' if len(c) > 6 else '')
              + '. Details: check_marker_timing.py')
    raw.set_annotations(mne.Annotations(
        onset=onsets, duration=np.zeros(len(onsets)),
        description=descriptions))

    _apply_montage(raw)
    return raw


def _volt_scale(chans, data):
    """Factor that converts the stored samples to volts, which MNE assumes.

    The stream header's unit is trusted when present. Without one, the size of
    the signal decides: EEG in volts has an SD far below 10 mV, so anything
    larger must be microvolts. Without this, power came out 10^12 too large
    and every absolute value was in unknown units.
    """
    unit = ''
    try:
        unit = (chans[0].get('unit') or [''])[0] or ''
    except Exception:
        pass
    u = unit.strip().lower()
    if u in ('microvolts', 'microvolt', 'uv', 'µv', 'μv'):
        return 1e-6, f'units: header says {unit}; scaled to V'
    if u in ('millivolts', 'millivolt', 'mv'):
        return 1e-3, f'units: header says {unit}; scaled to V'
    if u in ('volts', 'volt', 'v'):
        return 1.0, f'units: header says {unit}; kept as V'
    sd = float(np.median(np.std(data, axis=1)))
    if sd > 1e-2:
        return 1e-6, (f'units: not in header; median SD {sd:.3g} is too large '
                      f'for volts, so assumed µV and scaled to V')
    return 1.0, f'units: not in header; median SD {sd:.3g} looks like V; kept'


def load_fif(path):
    raw = mne.io.read_raw_fif(path, preload=True, verbose='error')
    _apply_montage(raw)
    return raw


def load_set(path):
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose='error')
    _apply_montage(raw)
    return raw


def standard_montage():
    """The template electrode layout, loaded in one place.

    MNE 1.13 renames 'standard_1020' to 'colin27_1020' and warns on every
    load. The layout is kept deliberately: positions drive bad-channel
    interpolation, so switching would change the cleaned data and needs a full
    re-run plus a check that T3/T4/T5/T6 exist in the new template. Before
    upgrading to MNE 1.14 (which removes the old name), do both.
    """
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=".*standard_1020.*deprecated",
                                category=FutureWarning)
        return mne.channels.make_standard_montage(cfg.MONTAGE)


_HEAD_SPHERE = None


def head_sphere():
    """(x, y, z, radius) in metres of the head circle for scalp maps.

    Once attached to data, the template's electrodes are in MNE "head"
    coordinates, whose origin is the midpoint between the ear points: not the
    centre of the electrode sphere. MNE's default topomap sphere is centred on
    that origin, which shifts every electrode on the map (frontal ones pushed
    outside the head outline, Cz off-centre). MNE's sphere='eeglab' would fix
    it but needs Fpz, Oz, T7 and T8 in the data; this cap has none of them, so
    it silently failed. The same EEGLAB rule is applied here from the
    template's Fpz/Oz/T7/T8: centre between T7-T8 (left-right) and Fpz-Oz
    (front-back) at their mean height; radius = mean distance to those four.
    The 10-20 rim (Fpz, T7, Oz, T8) then lies on the drawn head circle.
    """
    global _HEAD_SPHERE
    if _HEAD_SPHERE is None:
        # Positions as MNE uses them for plotting: set_montage converts the
        # template from MRI to HEAD coordinates (origin between the ears), so
        # the sphere must be computed in that frame, not the template's own.
        ref = ['Fpz', 'Oz', 'T7', 'T8']
        tmp = mne.create_info(ref, 500.0, 'eeg')
        tmp.set_montage(standard_montage(), verbose='error')
        pos = {c: tmp['chs'][i]['loc'][:3] for i, c in enumerate(ref)}
        fpz, oz, t7, t8 = (np.asarray(pos[c], float) for c in ref)
        # Height: just below the LOWEST electrode on this cap (Fp1/Fp2 sit
        # below the Fpz/Oz/T7/T8 line), so every electrode lies inside the
        # head outline and the outer ring sits at the rim.
        cap = sorted({c for v in cfg.REGIONS.values() for c in v})
        capinfo = mne.create_info(cap, 500.0, 'eeg')
        capinfo.set_montage(standard_montage(), on_missing='ignore', verbose='error')
        zs = [ch['loc'][2] for ch in capinfo['chs']
              if np.all(np.isfinite(ch['loc'][:3])) and np.any(ch['loc'][:3] != 0)]
        centre = np.array([(t7[0] + t8[0]) / 2, (fpz[1] + oz[1]) / 2, min(zs) - 0.004])
        _HEAD_SPHERE = (*centre.tolist(), 0.095)    # 0.095 m: MNE's standard head size
    return _HEAD_SPHERE


TOPO_SPHERE = (0.0, 0.0, 0.0, 0.095)


def topo_info(names):
    """Info for scalp maps: template positions SHIFTED so the head centre
    (head_sphere) is the coordinate origin. Use with sphere=TOPO_SPHERE.

    Passing an off-origin sphere to MNE is not enough: the head outline
    follows the sphere but the coloured (interpolated) disc stays centred on
    the origin, so the two drift apart. Moving the electrodes instead keeps
    outline, colour and electrodes on one centre. Plotting only; analysis
    (interpolation, Laplacian) keeps the original positions.
    Returns None if fewer than 4 channels have a position.
    """
    info = mne.create_info(list(names), 500.0, 'eeg')
    info.set_montage(standard_montage(), on_missing='ignore', verbose='error')
    c = np.array(head_sphere()[:3])
    ch_pos = {ch['ch_name']: ch['loc'][:3] - c for ch in info['chs']
              if np.all(np.isfinite(ch['loc'][:3])) and np.any(ch['loc'][:3] != 0)}
    if len(ch_pos) < 4:
        return None
    info = mne.pick_info(info, [info.ch_names.index(n) for n in ch_pos])
    info.set_montage(mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame='head'),
                     verbose='error')
    return info


def _apply_montage(raw):
    present = {c: cfg.CHANNEL_RENAME[c]
               for c in raw.ch_names if c in cfg.CHANNEL_RENAME}
    if present:
        raw.rename_channels(present)
    try:
        montage = standard_montage()
        raw.set_montage(montage, on_missing='warn', verbose='error')
    except Exception as e:
        print(f'[montage] could not set {cfg.MONTAGE}: {e}')


def load(path):
    """Load any supported file by extension."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    low = path.lower()
    if low.endswith('.xdf'):
        raw = load_xdf(path)
    elif low.endswith('.fif'):
        raw = load_fif(path)
    elif low.endswith('.set'):
        raw = load_set(path)
    else:
        raise ValueError(f'Unsupported file type: {path}')
    print(f'[load] {os.path.basename(path)}: {len(raw.ch_names)} channels, '
          f'{raw.times[-1]:.0f} s, {len(raw.annotations)} markers')
    return raw
