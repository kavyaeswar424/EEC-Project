r"""
run_eproj.py — the EPROJ (episodic projection) recording, processed exactly
like the main recording so its numbers can be set beside rest, meditation and
the n-back.

    python run_eproj.py <...task-eproj_run-01_eeg.xdf>
    python run_eproj.py <...task-eproj_run-01_eeg.xdf> --from analysis

Run run_analysis.py on the same session's task-main file FIRST: the EPROJ bands
use that session's individual alpha frequency (IAF, from eyes-closed rest), so
every condition is measured in identical theta / alpha / beta bands.

What it does (same functions and parameters as run_analysis.py):
  load -> preprocess (notch, band-pass, bad channels, average reference,
  ICA + ICLabel) -> the trc_eproj_ON..trc_eproj_OFF block as ONE continuous
  state (like meditation) -> band power, PSD, spectrogram, FOOOF, region
  metrics on normal and surface-Laplacian data, per-window tables.

Why the whole block: the EPROJ task reuses n-back marker names
(trc_block2back_ON, trc_eyesOpen1_ON, ...) with its own meaning, so its
inner phases are not split here. That needs the task's marker definitions.

Writes only to RESULTS_DIR/<sub>/<ses>/eproj/ (never the raw data, never the
main session's files). A previous run is moved to eproj/archive/<date>/.
"""

import os
import sys
import json
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_analysis as cfg
import FileLoading
import Preprocessing
import Segmentation
import Analysis
import run_analysis as ra

LABEL = 'eproj'
PREPROCESSED_FIF = 'eproj_preprocessed_raw.fif'
PREPROCESSED_INFO = 'eproj_preprocessing.json'


def main(path, start='load', force=False):
    import mne
    import numpy as np
    import pandas as pd

    if '_task-eproj' not in os.path.basename(path).lower():
        sys.exit('Expected a ..._task-eproj_..._eeg.xdf file. For the main recording '
                 'use run_analysis.py.')
    subject = ra._subject_from_path(path)
    session = ra._session_from_path(path)
    ses_dir = os.path.join(cfg.ensure_results_dir(), subject, session)
    out_dir = os.path.join(ses_dir, 'eproj')
    if os.path.exists(os.path.join(out_dir, 'summary.tsv')) and not force:
        sys.exit(f'{subject} {session} EPROJ is ALREADY ANALYSED; nothing was run.\n'
                 f'Results: {out_dir}\nTo redo it on purpose, add --force.')
    os.makedirs(out_dir, exist_ok=True)
    fif_path = os.path.join(out_dir, PREPROCESSED_FIF)
    info_path = os.path.join(out_dir, PREPROCESSED_INFO)
    if start == 'analysis' and not os.path.exists(fif_path):
        sys.exit(f'No checkpoint at {fif_path}. Run once without --from analysis first.')

    archived = _archive_previous(out_dir, keep_checkpoint=(start == 'analysis'))
    log = open(os.path.join(out_dir, 'log.txt'), 'w', encoding='utf-8')

    def say(msg):
        print(msg)
        log.write(msg + '\n')
        log.flush()

    say(f'=== {subject} / {session} / EPROJ ===')
    say(f'file: {os.path.basename(path)}')
    say(f'time: {datetime.datetime.now():%Y-%m-%d %H:%M}')
    if archived:
        say(f'previous outputs moved to {os.path.relpath(archived, out_dir)}')

    # IAF and bands from the SAME session's main recording, so EPROJ is
    # measured in exactly the bands every other condition was.
    iaf = None
    main_summary = os.path.join(ses_dir, 'summary.tsv')
    if os.path.exists(main_summary):
        s = pd.read_csv(main_summary, sep='\t')
        v = pd.to_numeric(s.get('iaf_rest_hz'), errors='coerce').dropna()
        iaf = float(v.iloc[0]) if len(v) else None
        say(f'IAF from the main recording ({session}/summary.tsv): '
            + (f'{iaf:.2f} Hz' if iaf else 'not found; fixed bands'))
    else:
        say(f'WARNING: no {session}/summary.tsv: run run_analysis.py on the task-main '
            f'file first. Using fixed bands, so EPROJ bands will NOT match the '
            f'other conditions.')
    bands = Analysis.bands_for(iaf)
    say('bands: ' + ', '.join(f'{k} {v[0]:.1f}-{v[1]:.1f}' for k, v in bands.items()))

    if start == 'analysis':
        say(f'start: analysis (reusing {PREPROCESSED_FIF}; preprocessing NOT re-run)')
        raw = mne.io.read_raw_fif(fif_path, preload=True, verbose='error')
        pre = {}
        if os.path.exists(info_path):
            with open(info_path, encoding='utf-8') as f:
                pre = json.load(f)
        ra._realign_markers(raw, path, say)
    else:
        raw = FileLoading.load(path)
        say('\npreprocessing (same settings as the main recording) ...')
        raw = Preprocessing.preprocess(raw)
        pre = dict(raw.info.get('temp') or {})
        raw.info['temp'] = None
        raw.save(fif_path, overwrite=True, verbose='error')
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(pre, f, indent=1, default=str)
        say(f'checkpoint saved: {PREPROCESSED_FIF}')

    say(raw.info.get('description') or 'units: not recorded')
    say(f"bad channels: {pre.get('bad_channels') or 'none'}")
    if 'ica_labels' in pre:
        say(f"ICA components removed: {[pre['ica_labels'][i] for i in pre['ica_excluded']]}")

    blocks = Segmentation.get_eproj_blocks(raw)
    if not blocks:
        say('No trc_eproj_ON ... trc_eproj_OFF block in this recording; nothing analysed.')
        log.close()
        sys.exit(1)
    raw_csd = Analysis.surface_laplacian(raw)
    analyse_blocks(raw, raw_csd, blocks, bands, iaf, out_dir, pre, say,
                   iaf_source=f'{session} main recording')
    say('next: python compare_states.py ' + subject)
    log.close()


def analyse_embedded(raw, raw_csd, blocks, bands, iaf, out_dir, pre, parent_say, session):
    """EPROJ block(s) that are PART of the main recording (session 2: one at
    the end; session 3: three runs at the start): same analysis, same output
    files, written to <ses>/eproj/ with its own log. blocks = output of
    Segmentation.get_eproj_blocks; raw is already preprocessed."""
    os.makedirs(out_dir, exist_ok=True)
    archived = _archive_previous(out_dir, keep_checkpoint=True)
    log = open(os.path.join(out_dir, 'log.txt'), 'w', encoding='utf-8')

    def say(msg):
        parent_say(msg)
        log.write(msg + '\n')
        log.flush()

    say(f'\n=== EPROJ block inside the main recording ({session}) ===')
    if archived:
        say(f'previous EPROJ outputs moved to {os.path.relpath(archived, out_dir)}')
    say('preprocessing: shared with the main recording (one ICA for the whole file)')
    analyse_blocks(raw, raw_csd, blocks, bands, iaf, out_dir, pre, say,
                   iaf_source=f'{session} main recording (same file)')
    log.close()


def analyse_blocks(raw, raw_csd, blocks, bands, iaf, out_dir, pre, say, iaf_source):
    """Everything after preprocessing, for every EPROJ block. Per block: band
    power, PSD, spectrogram, FOOOF, region metrics, per-window tables (files
    named after the block label, e.g. winspec_eproj_2.tsv). One summary.tsv,
    hypothesis_metrics.tsv and qc.tsv for all blocks together."""
    import numpy as np
    import pandas as pd
    say(f'EPROJ: {len(blocks)} block(s), each analysed as one continuous state'
        + (' (pooled later, like the n-back blocks)' if len(blocks) > 1 else ''))

    summary, roi_rows = [], []
    for label, seg in blocks:
        ra._analyse(seg, label, bands, out_dir, summary, say, iaf)
        summary[-1]['iaf_source'] = iaf_source

        # region metrics on the ordinary and the surface-Laplacian data
        t0 = seg.first_time - raw.first_time
        t1 = t0 + seg.times[-1]
        for data, prefix in ((raw, ''), (raw_csd, 'csd_')):
            if data is None:
                continue
            part = data.copy().crop(t0, t1)
            f, p, ch = Analysis.channel_psd(part)
            rows = Analysis.roi_metrics(f, p, ch, bands, label, prefix)
            for r in rows:
                r.update(n_trials=np.nan, data_s=round(float(part.times[-1]), 1))
            roi_rows.extend(rows)

        # per-window tables (same 2 s windows as the state blocks of the main run)
        got = Analysis.window_spectra(raw, t0=t0, t1=t1)
        if got is not None:
            f, P, ch, t = got
            Pc = None
            if raw_csd is not None:
                gc = Analysis.window_spectra(raw_csd, t0=t0, t1=t1)
                if gc is not None and gc[1].shape == P.shape:
                    Pc = gc[1]
            spec, chan = Analysis.window_tables(f, P, ch, t, bands, Pc)
            spec.to_csv(os.path.join(out_dir, f'winspec_{label}.tsv'), sep='\t',
                        index=False, float_format='%.5g')
            if chan is not None:
                chan.to_csv(os.path.join(out_dir, f'winchan_{label}.tsv'), sep='\t',
                            index=False, float_format='%.5g')

    pd.DataFrame(summary).to_csv(os.path.join(out_dir, 'summary.tsv'), sep='\t', index=False)
    pd.DataFrame(roi_rows).to_csv(os.path.join(out_dir, 'hypothesis_metrics.tsv'),
                                  sep='\t', index=False)
    say(f'wrote summary.tsv and hypothesis_metrics.tsv ({len(roi_rows)} rows)')
    ra._write_qc(out_dir, pre, summary, roi_rows, say)
    say(f'EPROJ done. results in {out_dir}')


def _archive_previous(out_dir, keep_checkpoint):
    """As run_analysis._archive_previous, for the EPROJ file names."""
    import shutil
    files = [f for f in os.listdir(out_dir) if os.path.isfile(os.path.join(out_dir, f))]
    move = [f for f in files if f.endswith(('.tsv', '.txt', '.json'))
            and not (keep_checkpoint and f == PREPROCESSED_INFO)]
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


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Analyse one EPROJ recording.')
    ap.add_argument('path', help='the ..._task-eproj_..._eeg.xdf recording')
    ap.add_argument('--from', dest='start', choices=['load', 'analysis'], default='load',
                    help="'analysis': reuse the saved preprocessed EPROJ data")
    ap.add_argument('--force', action='store_true',
                    help='redo an EPROJ recording that is already analysed')
    a = ap.parse_args()
    main(a.path, start=a.start, force=a.force)
