"""
config_analysis.py — every path and parameter in one place.

This is the ONLY file you edit to point the pipeline at your data or change
how it runs. Every other script reads from here, so a change made once takes
effect everywhere, and your methods section can quote this file directly.

NOTHING HERE TOUCHES DATA. It is settings only.
"""

import os

# ---------------------------------------------------------------------------
# PATHS  --  the only lines you must change for your machine
# ---------------------------------------------------------------------------
# Point DATA_DIR at the folder that holds your recordings (or set the
# SSM_WM_DATA_DIR environment variable). Keep it OUTSIDE this code folder,
# so data can never be committed with the code.
DATA_DIR = os.environ.get("SSM_WM_DATA_DIR", r"F:\SSM_WM_data")

# Where results and figures are written: the dataset's derivatives folder.
# Raw data (DATA_DIR\sub-*) is never written to; ensure_results_dir() refuses
# any RESULTS_DIR inside DATA_DIR that is not under DATA_DIR\derivatives.
RESULTS_DIR = os.environ.get("SSM_WM_RESULTS_DIR",
                             os.path.join(DATA_DIR, "derivatives", "eeg"))

# Previous run outputs are always moved to <session>/archive/<date>/ rather
# than overwritten. The preprocessed .fif is a few hundred MB, so it is only
# archived too when this is True; otherwise a full run replaces it.
ARCHIVE_CHECKPOINT = False

# ---------------------------------------------------------------------------
# RECORDING  --  describe the data as it was collected
# ---------------------------------------------------------------------------
SFREQ = 500                  # kept at the recorded rate, not downsampled
NOTCH = (50, 100)            # mains (India) and its harmonic inside the band
MONTAGE = 'standard_1020'

# Lowercase channel names from the amplifier -> standard 10-20 names, so the
# montage fits. Extend if your cap labels differ.
CHANNEL_RENAME = {
    'p4': 'P4', 'Cp6': 'CP6', 'Po3': 'PO3', 'Po4': 'PO4',
    'Fc1': 'FC1', 'Fc2': 'FC2', 'Af3': 'AF3', 'Cp1': 'CP1',
    'Cp2': 'CP2', 'Fc5': 'FC5', 'Fc6': 'FC6', 'Cp5': 'CP5',
}

# ---------------------------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------------------------
L_FREQ = 0.5                 # high-pass: remove drift
H_FREQ = 100.0               # wide enough for high gamma (55-95 Hz). The
                             # theta-beta analyses still stop at PSD_FMAX, and
                             # ICLabel was trained on 1-100 Hz data.
ICA_HIGHPASS = 1.0           # ICA fits better on 1 Hz-filtered data; weights
                             # are applied back to the L_FREQ data
REFERENCE = 'average'        # removes the single-earlobe asymmetry
ICA_METHOD = 'infomax'       # extended infomax, what ICLabel expects
ICA_EXCLUDE = ['muscle artifact', 'eye blink', 'heart beat',
               'line noise', 'channel noise']
BAD_CHANNEL_SD = 3.0         # flag channels this many SDs from mean variance
INTERPOLATE_BADS = True

# ---------------------------------------------------------------------------
# CONDITIONS  --  the marker pairs that bound each analysable block
# ---------------------------------------------------------------------------
# Each entry: a label -> the ON marker that starts it. The OFF marker is the
# same with _ON replaced by _OFF. Names are the task's trc_* labels
# (VA_n-back config.py, TRIGGER_LABELS). The pilot sessions recorded only the
# first EO/EC rest; the *_2 entries are kept for sessions that include them.
CONDITION_MARKERS = {
    'rest_eo_1': 'trc_eyesOpen1_ON',
    'rest_ec_1': 'trc_eyesClosed1_ON',
    'rest_eo_2': 'trc_eyesOpen2_ON',
    'rest_ec_2': 'trc_eyesClosed2_ON',
    'meditation': 'trc_meditation_ON',
    'prep': 'trc_meditationPrep_ON',
    'eproj': 'trc_eproj_ON',
}
# The n-back blocks are found by their own ON/OFF pairs and split by load.
NBACK_BLOCK_MARKERS = {
    'visual_0back': 'trc_block0back_ON',
    'visual_2back': 'trc_block2back_ON',
    'auditory_0back': 'trc_block0back_ON',
    'auditory_2back': 'trc_block2back_ON',
}
# Block markers do not say the modality, but every stimulus marker does
# (trc_vis0backToken3_ON, trc_aud2backToken1_ON, ...), so each block's
# modality is read from the tokens inside it. Practice trials send the same
# token markers but sit outside trc_block*_ON/OFF, so they are never counted.
NBACK_TOKEN_PATTERN = r'^trc_(vis|aud)([02])backToken\d+_ON$'
# Fallback only, for a recording without token markers: split the blocks at
# the longest pause, first set = [0], second = [1].
NBACK_MODALITY_ORDER = ('visual', 'auditory')
# The eyes-closed rest that gives individual alpha frequency.
IAF_CONDITION = 'rest_ec_1'

# ---------------------------------------------------------------------------
# SPECTRA
# ---------------------------------------------------------------------------
WELCH_WINDOW_S = 2.0         # 2 s windows -> 0.5 Hz resolution
WELCH_OVERLAP = 0.5          # 50 per cent overlap
PSD_FMIN = 1.0
PSD_FMAX = 45.0
SPECTROGRAM_WINDOW_S = 2.0   # spectrogram: one spectrum per non-overlapping
                             # 2 s window (0.5 Hz resolution)

# ---------------------------------------------------------------------------
# FREQUENCY BANDS
# ---------------------------------------------------------------------------
# Fixed edges, used when a participant's IAF cannot be found.
BANDS_FIXED = {
    'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
    'beta': (13, 30), 'gamma': (30, 45),
}
# IAF-relative bands: each edge is IAF + this offset, in Hz. Standard scheme
# (Klimesch). Alpha is IAF-centred; theta and beta hang off it. Delta and
# gamma stay fixed, as they do not track alpha.
BANDS_RELATIVE_TO_IAF = True
IAF_BAND_OFFSETS = {
    'delta': (1, 4),              # fixed
    'theta': (-6, -2),           # IAF-6 to IAF-2
    'alpha': (-2, +2),           # IAF-2 to IAF+2
    'beta': (+2, 30),            # IAF+2 to a FIXED 30 Hz. IAF+16 left
                                 # 26-30 Hz in no band when IAF was ~10 Hz.
    'gamma': (30, 45),           # fixed
}
IAF_FIXED_UPPER = {'beta'}       # bands whose upper edge is absolute, not IAF+x
IAF_SEARCH_RANGE = (7, 13)       # where to look for the alpha peak

# ---------------------------------------------------------------------------
# FOOOF / specparam
# ---------------------------------------------------------------------------
FOOOF_FREQ_RANGE = (2, 40)       # theta-beta fit. Starting at 1 Hz let the
                                 # steep sub-2 Hz bins dominate the log-log fit,
                                 # and a knee is likely over 1-45 Hz. Gamma gets
                                 # its own wide 'knee' fit (stage 2).
FOOOF_PEAK_WIDTH = (1, 8)
FOOOF_MAX_PEAKS = 6
FOOOF_APERIODIC = 'fixed'        # 'fixed' or 'knee'

# ---------------------------------------------------------------------------
# CHANNEL REGIONS  --  for region-averaged metrics and plots
# ---------------------------------------------------------------------------
REGIONS = {
    'frontal': ['Fp1', 'Fp2', 'F3', 'F4', 'F7', 'F8', 'Fz', 'AF3'],
    'central': ['C3', 'C4', 'Cz', 'FC1', 'FC2', 'FC5', 'FC6'],
    'parietal': ['P3', 'P4', 'Pz', 'CP1', 'CP2', 'CP5', 'CP6'],
    'occipital': ['O1', 'O2', 'PO3', 'PO4'],
    'temporal': ['T3', 'T4', 'T5', 'T6'],
}
# 'posterior' (used below) = occipital + parietal; 'all' = every channel.

# Region each band's per-block metric is averaged over (band power and FOOOF
# peak parameters), where that band is usually strongest.
BAND_ROI = {
    'delta': 'frontal', 'theta': 'frontal', 'alpha': 'posterior',
    'beta': 'central', 'gamma': 'all',
}
# Frontal-midline theta (working-memory load / focused attention marker).
FMT_CHANNELS = ['Fz']

# Regions of interest, fixed BEFORE looking at results (all confirmed on the
# cap by check_channels.py). The same band region is used in every condition:
# choosing electrodes per task would make condition differences inseparable
# from electrode differences.
ROIS = {
    'theta_fm':        ['Fz'],
    'alpha_post':      ['O1', 'O2', 'PO3', 'PO4', 'P3', 'P4', 'Pz'],
    'beta_fc':         ['FC1', 'FC2', 'C3', 'C4', 'Cz'],
    'beta_par':        ['P3', 'P4', 'Pz', 'CP1', 'CP2'],
    'gamma_po':        ['O1', 'O2', 'PO3', 'PO4', 'Pz'],
    'gamma_fc':        ['FC1', 'FC2', 'Cz'],
    'muscle_temporal': ['T3', 'T4'],       # control, not an outcome
    'explor_ct':       ['C3', 'C4', 'Cz', 'T3', 'T4'],   # exploratory
}
BAND_ROIS = {
    'theta': ['theta_fm'],
    'alpha': ['alpha_post'],
    'beta': ['beta_fc', 'beta_par'],
    'low_gamma': ['gamma_po', 'gamma_fc'],
    'high_gamma': ['gamma_po', 'gamma_fc'],
}
GAMMA_BANDS = {'low_gamma': (30, 45), 'high_gamma': (55, 95)}   # 50 Hz skipped
WIDE_FMAX = 95.0                 # region/gamma spectra go up to here
NOTCH_GAP = (47.0, 53.0)         # bins bridged over before the wide FOOOF fit,
                                 # so the notch dip is not read as low power

# Session equalisation. The SOA was 2.21 s in session 1 and 2.61 s in
# session 2, so a 60-trial block lasted 133 s vs 157 s. For the n-back,
# region metrics use one fixed window per trial (onset to onset + this),
# which gives both sessions the same 60 x 2.2 s of data per block. It must
# not exceed the shortest SOA, or windows would overlap the next stimulus.
EQUAL_TRIAL_S = 2.2
# Frontal alpha asymmetry = ln(alpha right) - ln(alpha left).
FAA_PAIR = ('F3', 'F4')                 # (left, right)


def ensure_results_dir():
    res = os.path.normcase(os.path.abspath(RESULTS_DIR))
    data = os.path.normcase(os.path.abspath(DATA_DIR))
    deriv = os.path.join(data, 'derivatives')
    if (res == data or res.startswith(data + os.sep)) and not res.startswith(deriv + os.sep):
        raise RuntimeError(f'RESULTS_DIR {RESULTS_DIR} is inside the raw data folder; '
                           f'results may only go under {deriv}.')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return RESULTS_DIR
