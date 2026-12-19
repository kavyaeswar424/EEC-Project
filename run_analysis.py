"""
run_analysis.py — the whole pipeline for one recording, end to end.

    python run_analysis.py path/to/sub-PAC001_..._eeg.xdf

Does: load -> preprocess -> segment by condition -> per-condition spectra,
IAF, band power and FOOOF -> write one results folder per participant.

Run it on ONE file first and read the printout before trusting a batch. It
writes only to RESULTS_DIR (config), never back to the data.

Outputs, under RESULTS_DIR/<subject>/<session>/:
    bandpower_<condition>.tsv     relative band power per channel and region
    bandpower_abs_<condition>.tsv absolute band power per channel and region
    psd_<condition>.tsv           Welch PSD per channel and ROI (1-45 Hz)
    spectrogram_<condition>.tsv   PSD per 2 s window, per ROI
    winspec_<condition>.tsv       PSD per window (2 s, or one per n-back
                                  trial), per region, 1-95 Hz
    winchan_<condition>.tsv       band power and 1/f exponent per window,
                                  per channel (for topomap statistics)
    fooof_<condition>.tsv         FOOOF parameters per channel
    summary.tsv                   one row per condition: IAF, all metrics
    log.txt                       what ran, what was found, what was skipped
"""

import os
import sys
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_analysis as cfg
import FileLoading
import Preprocessing
import Segmentation
import Analysis


PREPROCESSED_FIF = 'preprocessed_raw.fif'      # checkpoint after preprocessing
PREPROCESSED_INFO = 'preprocessing.json'       # bad channels + ICA record


def main(path, start='load', force=False):
    """start='load': full run from the recording (saves a checkpoint after
    preprocessing). start='analysis': skip loading and preprocessing and
    reuse that checkpoint."""
    import json
    import mne
    import numpy as np
    import pandas as pd

    if '_task-eproj' in os.path.basename(path).lower():
        sys.exit('This is an EPROJ recording. It reuses n-back marker names '
                 '(trc_block2back_ON, ...) with a different meaning, so this pipeline '
                 'would misread it. Run it on the task-main file instead.')

    subject = _subject_from_path(path)
    session = _session_from_path(path)
    out_dir = os.path.join(cfg.ensure_results_dir(), subject, session)
    done = os.path.join(out_dir, 'summary.tsv')
    if os.path.exists(done) and not force:
        when = datetime.datetime.fromtimestamp(os.path.getmtime(done))
        sys.exit(f'{subject} {session} is ALREADY ANALYSED ({when:%Y-%m-%d %H:%M}); '
                 f'nothing was run.\nResults: {out_dir}\n'
                 'Next: make the figures (RUN_ALL_FIGURES.bat). To redo the analysis '
                 'on purpose (e.g. after a config change), add --force.')
    os.makedirs(out_dir, exist_ok=True)
    fif_path = os.path.join(out_dir, PREPROCESSED_FIF)
    info_path = os.path.join(out_dir, PREPROCESSED_INFO)
    if start == 'analysis' and not os.path.exists(fif_path):
        sys.exit(f'No checkpoint at {fif_path}.\n'
                 f'Run once without --from analysis first.')

    archived = _archive_previous(out_dir, keep_checkpoint=(start == 'analysis'))
    log = open(os.path.join(out_dir, 'log.txt'), 'w', encoding='utf-8')

    def say(msg):
        print(msg)
        log.write(msg + '\n')
        log.flush()

    say(f'=== {subject} / {session} ===')
    say(f'file: {os.path.basename(path)}')
    say(f'time: {datetime.datetime.now():%Y-%m-%d %H:%M}')
    if archived:
        say(f'previous outputs moved to {os.path.relpath(archived, out_dir)}')

    if start == 'analysis':
        say(f'start: analysis (reusing {PREPROCESSED_FIF}; preprocessing '
            f'NOT re-run)')
        raw = mne.io.read_raw_fif(fif_path, preload=True, verbose='error')
        pre = {}
        if os.path.exists(info_path):
            with open(info_path, encoding='utf-8') as f:
                pre = json.load(f)
        _realign_markers(raw, path, say)
        say(f'present: {Segmentation.available_conditions(raw)}')
    else:
        raw = FileLoading.load(path)
        say(f'present: {Segmentation.available_conditions(raw)}')
        say('\npreprocessing ...')
        raw = Preprocessing.preprocess(raw)
        pre = dict(raw.info.get('temp') or {})
        raw.info['temp'] = None            # not storable in .fif; saved as json
        raw.save(fif_path, overwrite=True, verbose='error')
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(pre, f, indent=1, default=str)
        say(f'checkpoint saved: {PREPROCESSED_FIF}')

    say(raw.info.get('description') or 'units: not recorded (older checkpoint)')
    say(f"bad channels: {pre.get('bad_channels') or 'none'}")
    if pre.get('bad_channels_dropped'):
        say(f"  dropped (no position): {pre['bad_channels_dropped']}")
    if 'ica_n_components' in pre:
        say(f"ICA fitted with {pre['ica_n_components']} components (data rank)")
    if 'ica_labels' in pre:
        say(f"ICA components removed: "
            f"{[pre['ica_labels'][i] for i in pre['ica_excluded']]}")

    # IAF from eyes-closed rest, used for every condition's bands
    iaf = None
    iaf_seg = Segmentation.get_condition(raw, cfg.IAF_CONDITION)
    if iaf_seg is not None:
        iaf = Analysis.find_iaf(iaf_seg)
    say(f'\nIAF: {iaf:.2f} Hz' if iaf else
        '\nIAF: not found; falling back to fixed bands')
    bands = Analysis.bands_for(iaf)
    say(f'bands: ' + ', '.join(f'{k} {v[0]:.1f}-{v[1]:.1f}'
                               for k, v in bands.items()))

    summary = []
    roi_rows = []                      # -> hypothesis_metrics.tsv
    raw_csd = Analysis.surface_laplacian(raw)

    def regions(label, seg=None, onsets=None):
        """Region metrics on the ordinary and the Laplacian data. State blocks
        use the continuous segment; n-back blocks use one window per trial."""
        for data, prefix in ((raw, ''), (raw_csd, 'csd_')):
            if data is None:
                continue
            if onsets is not None:
                f, p, ch, n = Analysis.trial_psd(data, onsets)
                dur = n * cfg.EQUAL_TRIAL_S
            else:
                part = data.copy().crop(seg.first_time - data.first_time,
                                        seg.first_time - data.first_time + seg.times[-1])
                f, p, ch = Analysis.channel_psd(part)
                n, dur = np.nan, part.times[-1]
            rows = Analysis.roi_metrics(f, p, ch, bands, label, prefix)
            for r in rows:
                r.update(n_trials=n, data_s=round(float(dur), 1))
            roi_rows.extend(rows)
        windows(label, seg, onsets)

    def windows(label, seg=None, onsets=None):
        """Per-window tables for the report's main figures (spread, per-
        frequency and per-electrode statistics): winspec_ and winchan_."""
        if onsets is not None:
            kw = dict(onsets=onsets)
        else:
            t0 = seg.first_time - raw.first_time
            kw = dict(t0=t0, t1=t0 + seg.times[-1])
        got = Analysis.window_spectra(raw, **kw)
        if got is None:
            return
        f, P, ch, t = got
        Pc = None
        if raw_csd is not None:
            gc = Analysis.window_spectra(raw_csd, **kw)
            if gc is not None and gc[1].shape == P.shape:
                Pc = gc[1]
        spec, chan = Analysis.window_tables(f, P, ch, t, bands, Pc)
        spec.to_csv(os.path.join(out_dir, f'winspec_{label}.tsv'), sep='\t',
                    index=False, float_format='%.5g')
        if chan is not None:
            chan.to_csv(os.path.join(out_dir, f'winchan_{label}.tsv'), sep='\t',
                        index=False, float_format='%.5g')

    # the continuous-state conditions
    for label in cfg.CONDITION_MARKERS:
        if label in ('prep', 'eproj'):
            continue                       # not spectral-analysed here
        seg = Segmentation.get_condition(raw, label)
        if seg is None:
            continue
        _analyse(seg, label, bands, out_dir, summary, say, iaf)
        regions(label, seg=seg)

    # the n-back blocks, by modality and load
    nb = Segmentation.get_nback_blocks(raw)     # modality from stimulus markers
    for (modality, load, i), seg in sorted(nb.items(),
                                           key=lambda kv: kv[1].first_time):
        label = f'nback_{modality}_{load}_{i}'
        say(f'  {label}: starts at {seg.first_time:.0f} s')
        _analyse(seg, label, bands, out_dir, summary, say, iaf)
        t0 = seg.first_time - raw.first_time
        onsets = [t for t, _, _ in Segmentation.block_tokens(
            raw, t0 - 1e-6, t0 + seg.times[-1] + 1e-6)]
        regions(label, onsets=onsets)
        say(f'    {len(onsets)} trials -> {len(onsets)} x {cfg.EQUAL_TRIAL_S} s '
            f'windows for region metrics (session-equalised)')
    n_blocks = {k: sum(1 for (_, ld, _) in nb if ld == k) for k in ('0back', '2back')}
    if nb and n_blocks != {'0back': 4, '2back': 4}:
        say(f'  WARNING: n-back blocks found {n_blocks}; the protocol has 4 of each. '
            f'Check the block list above against check_markers.py.')

    # EPROJ block(s) inside this recording (session 2: one; session 3: three):
    # analysed into <ses>/eproj/ exactly as run_eproj.py does for a separate file.
    eproj_blocks = Segmentation.get_eproj_blocks(raw)
    if eproj_blocks:
        import run_eproj
        run_eproj.analyse_embedded(raw, raw_csd, eproj_blocks, bands, iaf,
                                   os.path.join(out_dir, 'eproj'), pre, say, session)

    if summary:
        pd.DataFrame(summary).to_csv(
            os.path.join(out_dir, 'summary.tsv'), sep='\t', index=False)
        say(f'\nwrote summary.tsv with {len(summary)} conditions')
    if roi_rows:
        pd.DataFrame(roi_rows).to_csv(
            os.path.join(out_dir, 'hypothesis_metrics.tsv'), sep='\t', index=False)
        say(f'wrote hypothesis_metrics.tsv ({len(roi_rows)} rows)')
    _write_qc(out_dir, pre, summary, roi_rows, say)
    say(f'\ndone. results in {out_dir}')
    log.close()


def _realign_markers(raw, path, say):
    """A saved checkpoint keeps the markers as they were placed when it was
    made. Re-read them from the recording, aligned to the EEG time stamps
    (FileLoading.marker_onsets), so a fix to marker timing needs no new ICA."""
    if not (path.lower().endswith('.xdf') and os.path.exists(path)):
        say('markers: kept from the checkpoint (recording not found to re-read them)')
        return
    old = len(raw.annotations)
    ann, note = FileLoading.xdf_annotations(path, raw)
    raw.set_annotations(ann)
    say(f'markers: re-read from the recording, {note} ({old} -> {len(ann)} markers)')


def _write_qc(out_dir, pre, summary, roi_rows, say):
    """qc.tsv: one row per check, so sessions and participants can be lined up."""
    from collections import Counter
    import pandas as pd
    bads = list(pre.get('bad_channels') or [])
    labels = pre.get('ica_labels') or []
    removed = Counter(labels[i] for i in pre.get('ica_excluded') or [])
    rows = [('bad_channels', ', '.join(bads) or 'none'),
            ('n_bad_channels', len(bads)),
            ('ica_components', pre.get('ica_n_components', '')),
            ('ica_removed', sum(removed.values()))]
    rows += [(f'ica_removed_{k.replace(" ", "_")}', v) for k, v in removed.items()]
    # interpolated channels inside a region make that region partly estimated
    for roi, chans in cfg.ROIS.items():
        hit = [c for c in chans if c in bads]
        if hit:
            rows.append((f'interpolated_in_{roi}', ', '.join(hit)))
    if 'FAA_PAIR' in dir(cfg):
        hit = [c for c in cfg.FAA_PAIR if c in bads]
        if hit:
            rows.append(('interpolated_in_faa_pair', ', '.join(hit)))
    blocks = Counter(r['condition'].rsplit('_', 1)[0] if r['condition'].startswith('nback_')
                     else r['condition'] for r in summary)
    rows += [(f'blocks_{k}', v) for k, v in sorted(blocks.items())]
    if roi_rows:
        df = pd.DataFrame(roi_rows)
        for tag in ('main', 'wide'):
            r2 = df[(df['measure'] == f'r2_{tag}')]['value']
            if len(r2):
                rows.append((f'fooof_r2_{tag}_min', round(float(r2.min()), 3)))
        mus = df[df['measure'] == 'slope_30_95']
        for _, r in mus.iterrows():
            rows.append((f'muscle_slope_{r["condition"]}', round(r['value'], 2)))
    pd.DataFrame(rows, columns=['check', 'value']).to_csv(
        os.path.join(out_dir, 'qc.tsv'), sep='\t', index=False)
    flagged = [k for k, _ in rows if k.startswith('interpolated_in_')]
    say(f'wrote qc.tsv' + (f' (regions with interpolated channels: '
                           f'{", ".join(f.replace("interpolated_in_", "") for f in flagged)})'
                           if flagged else ''))


def _archive_previous(out_dir, keep_checkpoint):
    """Move the last run's tables and log into archive/<its date>/ so a new
    run never overwrites them.

    The preprocessed .fif is large, so it is only archived when
    cfg.ARCHIVE_CHECKPOINT is True; otherwise a full run replaces it. A
    --from analysis run reads the checkpoint and its json, so both stay in
    place (the json is copied into the archive for the record).
    """
    import shutil
    files = [f for f in os.listdir(out_dir)
             if os.path.isfile(os.path.join(out_dir, f))]
    move = [f for f in files if f.endswith(('.tsv', '.txt', '.json'))
            and not (keep_checkpoint and f == PREPROCESSED_INFO)]
    if (not keep_checkpoint and getattr(cfg, 'ARCHIVE_CHECKPOINT', False)
            and PREPROCESSED_FIF in files):
        move.append(PREPROCESSED_FIF)
    if not move:
        return None
    ref = 'log.txt' if 'log.txt' in files else move[0]
    stamp = datetime.datetime.fromtimestamp(
        os.path.getmtime(os.path.join(out_dir, ref))).strftime('%Y-%m-%d_%H%M')
    dest = os.path.join(out_dir, 'archive', stamp)
    k = 2
    while os.path.exists(dest):
        dest = os.path.join(out_dir, 'archive', f'{stamp}_{k}')
        k += 1
    os.makedirs(dest)
    for f in move:
        shutil.move(os.path.join(out_dir, f), os.path.join(dest, f))
    if keep_checkpoint and PREPROCESSED_INFO in files:
        shutil.copy2(os.path.join(out_dir, PREPROCESSED_INFO), dest)
    return dest


def _analyse(seg, label, bands, out_dir, summary, say, iaf=None):
    def save(df, name, **kw):
        df.to_csv(os.path.join(out_dir, f'{name}_{label}.tsv'), sep='\t', **kw)

    bp = Analysis.band_power(seg, bands, relative=True)
    save(bp, 'bandpower')
    bp_abs = Analysis.band_power(seg, bands, relative=False)
    save(bp_abs, 'bandpower_abs')
    save(Analysis.psd_table(seg), 'psd')
    sg = Analysis.spectrogram(seg)
    if sg is not None:
        save(sg, 'spectrogram', index=False)

    ff = Analysis.fooof_segment(seg, bands=bands)
    if ff is not None:
        save(ff, 'fooof')

    row = {'condition': label, 'duration_s': round(seg.times[-1], 1),
           'block_start_s': round(float(seg.first_time), 3),   # for timelines
           'iaf_rest_hz': iaf}
    row.update(Analysis.block_metrics(seg, bands, bp, bp_abs, ff))
    summary.append(row)
    say(f'  {label}: analysed ({seg.times[-1]:.0f} s)')


def _bids_entity(path, prefix):
    """Find a BIDS entity (e.g. 'sub-', 'ses-') in the path.

    Folder names are checked first, then the filename, so that the folder
    layout (sub-XXX/ses-YY/eeg/...) wins if the filename was mislabelled at
    recording time.
    """
    folders = os.path.normpath(os.path.dirname(path)).split(os.sep)
    for part in reversed(folders):
        if part.startswith(prefix):
            return part
    for part in os.path.basename(path).split('_'):
        if part.startswith(prefix):
            return part
    return None


def _subject_from_path(path):
    return (_bids_entity(path, 'sub-')
            or os.path.splitext(os.path.basename(path))[0])


def _session_from_path(path):
    # Fall back to the file name, so two files never share a results folder.
    return (_bids_entity(path, 'ses-')
            or os.path.splitext(os.path.basename(path))[0])


def _modality_from_path(path):
    low = os.path.basename(path).lower()
    if 'auditory' in low:
        return 'auditory'
    if 'visual' in low:
        return 'visual'
    return 'unknown'


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(
        description='Run the pipeline on one recording.')
    ap.add_argument('path', help='the recording (.xdf, .fif or .set)')
    ap.add_argument('--from', dest='start', choices=['load', 'analysis'],
                    default='load',
                    help="'load' (default): everything, from the recording. "
                         "'analysis': reuse the saved preprocessed data and "
                         "redo only segmentation and metrics.")
    ap.add_argument('--force', action='store_true',
                    help='redo a session that is already analysed (old results '
                         'are moved to archive/)')
    a = ap.parse_args()
    main(a.path, start=a.start, force=a.force)
