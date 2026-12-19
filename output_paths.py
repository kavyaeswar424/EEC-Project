r"""
output_paths.py — ONE place that decides where every figure / report goes and
what it is called, so a folder or file says by itself which participant,
which session(s) and which analysis it holds.

Layout (under config_analysis.RESULTS_DIR = F:\SSM_WM_data\derivatives\eeg):

    sub-PAC003\
      ses-01\                    numbers computed from the session-1 recording
        eproj\                   (run_analysis.py / run_eproj.py; tables only)
      ses-02\  ...
      analyses\
        INDEX.html               every analysis run for this participant, newest first
        01_all_conditions_overview\
          sub-PAC003_ses-01_vs_ses-02_2026-11-26_1530\
            ABOUT.txt            participant, sessions, what was done, inputs, date
            sub-PAC003_ses-01_vs_ses-02_<figure name>.png / .pdf
        02_EPROJ_vs_rest_meditation_workingmemory\
          sub-PAC003_ses-02_<date>\ ...
        03_hypothesis_tests_statistics\ ...
        ...

A new dated folder every run; nothing existing is overwritten.
Writes only under RESULTS_DIR (inside derivatives); never touches raw data.
"""

import datetime
import os
import re

import config_analysis as cfg

# key -> (folder name, one-line description shown in ABOUT.txt and INDEX.html)
ANALYSES = {
    'overview': (
        '01_all_conditions_overview',
        'All conditions (rest EO/EC, 0-back, 2-back visual/auditory, meditation), '
        'sessions side by side: spectra, band power, scalp maps, 1/f (FOOOF), alpha '
        'across the session. Script: make_report.py'),
    'states': (
        '02_EPROJ_vs_rest_meditation_workingmemory',
        'EPROJ (episodic projection) beside rest EO/EC, meditation, 0-back and 2-back, '
        'one session: spectra (C1), scalp maps (C2), EPROJ minus each state (C3), '
        'region values (C4). Script: compare_states.py'),
    'hyp_stats': (
        '03_hypothesis_tests_statistics_H1_H2_H3',
        'Within-person tests of H1 (load), H2 (meditation), H3 (stability), session 1 '
        'and session 2: bootstrap estimates with 95% CI, verdict tables. Script: hypothesis_tests.py'),
    'hyp_figs': (
        '04_hypothesis_figures_spectra_scalpmaps_H1_H2_H3',
        'The data behind each hypothesis: spectra and scalp maps, rows = sessions, '
        'raw power in dB (300 dpi PNG + vector PDF). Script: hypothesis_figures.py'),
    'h2_beta': (
        '05_H2_meditation_vs_rest_vs_2back_theta_alpha_beta',
        'H2 with all three bands: theta, alpha and beta spectra + the three H2 scalp '
        'maps, raw power and periodic power (1/f removed). Script: h2_theta_alpha_beta_figures.py'),
    'h1_periodic': (
        '06_H1_workload_2back_vs_0back_periodic_power',
        'H1 (2-back vs 0-back) on periodic power, 1/f removed by spectral '
        'parameterisation: theta/alpha and exploratory beta. Script: h1_periodic_figures.py'),
    'gamma': (
        '07_gamma_broadband_and_slow_gamma',
        'Broadband (30-80 Hz) and slow (24-34 Hz) gamma in every condition, rows = '
        'sessions: PSDs, change-in-power spectra, scalp maps, statistics with FDR. '
        'Gamma pipeline of Biswas et al. 2026 adapted to this experiment. '
        'Script: gamma_analysis.py'),
    'snapshot': (
        '08_band_power_snapshot_all_bands_all_blocks',
        'Every band (delta to gamma), every block, rows = sessions: PSD per region '
        'and scalp maps, normal and 1/f removed, from the artefact-checked trials of '
        'the gamma pipeline. Script: band_snapshot.py'),
    'h2_all': (
        '09_H2_meditation_vs_rest_vs_2back_theta_alpha_beta_gamma',
        'H2 figure with all bands in one: FM theta, posterior alpha, fronto-central '
        'beta and fronto-temporal gamma spectra (rest EC, meditation, auditory 2-back) '
        'plus difference maps; rows = sessions; raw and 1/f removed. From the '
        'artefact-checked trials of the gamma pipeline. Script: h2_all_bands_figure.py'),
    'eproj': (
        '10_EPROJ_all_sessions_and_vs_rest',
        'EPROJ blocks of every session (spectra and band maps, theta to gamma) and EPROJ '
        'vs rest EO / EC (spectra, difference maps, bootstrap statistics). From the '
        'artefact-checked trials of the gamma pipeline. Script: eproj_figures.py'),
    'prelim': (
        '11_preliminary_PSD_spectrograms_all_channels_slides',
        'Preliminary look, as PowerPoint: raw power spectra of every channel (sessions '
        'side by side, conditions overlaid), a head-layout overview per session, and '
        'spectrograms of rest and meditation per channel. From the artefact-checked '
        'trials of the gamma pipeline. Script: prelim_slides.py'),
    'standard': (
        '12_standard_pipeline_analysis_slides',
        'Analysis deck of the standard pipeline, one visual per step: blocks, bad channels '
        '(tests and reasons, sessions compared), robust average vs bipolar reference, trials '
        'kept, spectra raw and 1/f removed, spectrograms (raw and SPRiNT) with band lines, '
        'working-memory and EPROJ epochs, meditation alpha over time. Fixed axes throughout. '
        'Scripts: standard_pipeline.py, analysis_slides.py'),
}


def session_label(sessions):
    """['ses-02'] -> 'ses-02';  ['ses-01', 'ses-02'] -> 'ses-01_vs_ses-02';
    three or more -> 'ses-01-02-03' (short, so paths stay under Windows' 260
    characters; ABOUT.txt lists the sessions in full)."""
    sessions = list(sessions)
    if not sessions:
        return 'no-session'
    if len(sessions) <= 2:
        return '_vs_'.join(sessions)
    return 'ses-' + '-'.join(s.replace('ses-', '') for s in sessions)


MAX_PATH = 259          # Windows refuses longer file paths


def check_path(path):
    """Stop with a clear message (instead of 'No such file or directory')
    when a file path would be too long for Windows."""
    if len(os.path.abspath(path)) > MAX_PATH:
        raise SystemExit(f'Path too long for Windows ({len(os.path.abspath(path))} > '
                         f'{MAX_PATH} characters); shorten the file name in the script:\n{path}')
    return path


def new_dir(sub_dir, key, sub, sessions, extra=''):
    """Make and return a NEW folder for one run of one analysis, plus the
    file-name prefix every file in it should carry ('sub-X_ses-NN_')."""
    folder, _ = ANALYSES[key]
    ses = session_label(sessions)
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    name = f'{sub}_{ses}_{stamp}' + (f'_{extra}' if extra else '')
    base = os.path.join(sub_dir, 'analyses', folder, name)
    out, k = base, 2
    while os.path.exists(out):
        out, k = f'{base}_{k}', k + 1
    os.makedirs(out)
    return out, f'{sub}_{ses}_'


def write_about(out, key, sub, sessions, sub_dir, notes=()):
    """ABOUT.txt: what is in this folder, in plain words, and where it came from."""
    folder, desc = ANALYSES[key]
    lines = [f'Participant : {sub}',
             f'Session(s)  : {", ".join(sessions)}',
             f'Analysis    : {folder}',
             f'What        : {desc}',
             f'Made        : {datetime.datetime.now():%Y-%m-%d %H:%M}',
             '',
             'Built from these per-session result folders (never from raw data directly):']
    for s in sessions:
        lines.append(f'  {s}: {os.path.join(sub_dir, s)}')
        rec, when = _recording_of(os.path.join(sub_dir, s))
        lines.append(f'        recording: {rec}   (analysed {when})')
    lines += [''] + list(notes)
    with open(os.path.join(out, 'ABOUT.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    write_index(sub_dir, sub)


def _recording_of(ses_dir):
    """The .xdf file name and run time, from the 'file:' line of log.txt."""
    log = os.path.join(ses_dir, 'log.txt')
    if not os.path.exists(log):
        return '?', '?'
    rec = '?'
    with open(log, encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            if line.startswith('file:'):
                rec = line.split(':', 1)[1].strip()
                break
    when = datetime.datetime.fromtimestamp(os.path.getmtime(log)).strftime('%Y-%m-%d %H:%M')
    return rec, when


def write_index(sub_dir, sub):
    """analyses/INDEX.html: every analysis folder for this participant."""
    root = os.path.join(sub_dir, 'analyses')
    if not os.path.isdir(root):
        return
    parts = [f'<!doctype html><meta charset="utf-8"><title>{sub} analyses</title>',
             '<style>body{font:15px system-ui,Arial,sans-serif;max-width:900px;margin:2rem auto;'
             'padding:0 1rem;color:#1F2937;background:#fff}h2{font-size:1.05rem;margin-top:1.8rem}'
             '.d{color:#6B7280;font-size:.9rem}li{margin:.2rem 0}</style>',
             f'<h1>{sub}: all analyses</h1>',
             '<p class="d">Newest first. Each folder name = participant_session(s)_date. '
             'Open ABOUT.txt in a folder for what it contains.</p>']
    descs = {f: d for f, d in ANALYSES.values()}
    for folder in sorted(os.listdir(root)):
        p = os.path.join(root, folder)
        if not os.path.isdir(p):
            continue
        runs = sorted((r for r in os.listdir(p) if os.path.isdir(os.path.join(p, r))),
                      key=lambda r: os.path.getmtime(os.path.join(p, r)), reverse=True)
        parts.append(f'<h2>{folder}</h2><p class="d">{descs.get(folder, "")}</p><ul>')
        for r in runs:
            htmls = [h for h in os.listdir(os.path.join(p, r)) if h.endswith('.html')]
            link = f'{folder}/{r}/{htmls[0]}' if htmls else f'{folder}/{r}/'
            parts.append(f'<li><a href="{link}">{r}</a> · <a href="{folder}/{r}/">folder</a></li>')
        parts.append('</ul>')
    with open(os.path.join(root, 'INDEX.html'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))


def clean_name(name):
    """Drop the old 'poster' / 'pilot' words from a figure name."""
    name = re.sub(r'_?poster_?', '_', name)
    return re.sub(r'_+', '_', name).strip('_')
