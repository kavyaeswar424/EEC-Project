"""
Segmentation.py — cut the continuous recording into condition blocks.

This is the piece that turns the marker scheme into analysable data. Each
block is bounded by an _ON / _OFF marker pair. For a long state like
meditation it returns one continuous segment; for the n-back it returns one
segment per block, split by load (0-back / 2-back) and by modality.

Returns MNE Raw segments (cropped copies), not epochs, because the resting
and meditation blocks are continuous states, not trial-locked events. The
n-back segments can be epoched later if you want trial-level analysis.

Reads annotations already on the Raw; touches no files.
"""

import re
from collections import Counter

import numpy as np

import config_analysis as cfg


EPROJ_ON = cfg.CONDITION_MARKERS.get('eproj', 'trc_eproj_ON')
EPROJ_OFF = EPROJ_ON.replace('_ON', '_OFF')


def _all_times(raw, description):
    ann = raw.annotations
    return [ann.onset[i] for i in range(len(ann)) if ann.description[i] == description]


def eproj_windows(raw):
    """(start, end) of every EPROJ block (trc_eproj_ON to the next _OFF)."""
    offs = sorted(_all_times(raw, EPROJ_OFF))
    out = []
    for t in sorted(_all_times(raw, EPROJ_ON)):
        later = [o for o in offs if o > t]
        if later:
            out.append((t, later[0]))
    return out


def get_eproj_blocks(raw):
    """[(label, Raw crop)] for every EPROJ block, in time order.
    One block -> label 'eproj'; several (e.g. ses-03: three runs) ->
    'eproj_1', 'eproj_2', ... so each is analysed and later pooled."""
    wins = eproj_windows(raw)
    out = []
    for i, (t0, t1) in enumerate(wins, start=1):
        label = 'eproj' if len(wins) == 1 else f'eproj_{i}'
        out.append((label, raw.copy().crop(tmin=t0, tmax=min(t1, raw.times[-1]))))
        print(f'[segment] {label}: {t1 - t0:.0f} s (starts {t0:.0f} s)')
    return out


def _marker_times(raw, description):
    """Onset times (s) of every annotation matching a description exactly.

    Markers INSIDE an EPROJ block are left out (except EPROJ's own ON/OFF):
    the EPROJ task reuses n-back and rest marker names (trc_block2back_ON,
    trc_eyesOpen1_ON, ...) with its own meaning, so when EPROJ is part of the
    main recording they must not be read as n-back blocks or rest. Recordings
    without an EPROJ block are unaffected.
    """
    times = _all_times(raw, description)
    if description in (EPROJ_ON, EPROJ_OFF):
        return times
    wins = eproj_windows(raw)
    return [t for t in times if not any(a <= t <= b for a, b in wins)]


def _pairs(raw, on_name):
    """(start, end) times for each ON/OFF pair of a marker.

    Pairs each ON with the next OFF after it. Unmatched markers are skipped
    with a warning, so a truncated recording does not crash the pipeline.
    """
    off_name = on_name.replace('_ON', '_OFF')
    ons = sorted(_marker_times(raw, on_name))
    offs = sorted(_marker_times(raw, off_name))
    out = []
    for t_on in ons:
        later = [t for t in offs if t > t_on]
        if not later:
            print(f'[segment] {on_name} at {t_on:.1f}s has no following '
                  f'{off_name}; skipped (recording may be truncated).')
            continue
        out.append((t_on, later[0]))
    return out


def get_condition(raw, label):
    """Return the Raw cropped to one named condition, or None if absent.

    label is a key of cfg.CONDITION_MARKERS (meditation, rest_ec_1, ...).
    Uses the first ON/OFF pair; these conditions occur once.
    """
    on_name = cfg.CONDITION_MARKERS.get(label)
    if on_name is None:
        raise KeyError(f'Unknown condition: {label}')
    pairs = _pairs(raw, on_name)
    if not pairs:
        print(f'[segment] {label}: no {on_name} found; skipped.')
        return None
    t0, t1 = pairs[0]
    seg = raw.copy().crop(tmin=t0, tmax=min(t1, raw.times[-1]))
    print(f'[segment] {label}: {t1 - t0:.0f} s')
    return seg


TOKEN = re.compile(cfg.NBACK_TOKEN_PATTERN)
MODALITY = {'vis': 'visual', 'aud': 'auditory'}


def block_tokens(raw, t0, t1):
    """Stimulus-onset annotations strictly inside one block: (onset s,
    modality, load digit). Practice trials lie outside every block."""
    ann = raw.annotations
    out = []
    for on, desc in zip(ann.onset, ann.description):
        if t0 < on < t1:
            m = TOKEN.match(desc)
            if m:
                out.append((float(on), MODALITY[m.group(1)], m.group(2)))
    return out


def _token_modality(raw, t0, t1, load):
    toks = block_tokens(raw, t0, t1)
    if not toks:
        return None
    kinds = Counter((mod, ld) for _, mod, ld in toks)
    (mod, ld), _ = kinds.most_common(1)[0]
    if len(kinds) > 1 or ld != load[0]:
        print(f'[segment] WARNING: block at {t0:.0f} s ({load}) holds tokens '
              f'{dict(kinds)}; labelled {mod} by majority.')
    return mod


def get_nback_blocks(raw):
    """Return {(modality, load, i): Raw} for every n-back block.

    Load comes from the block marker (trc_block0back_ON / trc_block2back_ON)
    and modality from the stimulus markers inside the block. Only if a
    recording has no token markers does it fall back to splitting at the
    longest pause. i counts blocks of one modality+load, in time order.
    """
    blocks = []
    for load, on_name in (('0back', 'trc_block0back_ON'),
                          ('2back', 'trc_block2back_ON')):
        for t0, t1 in _pairs(raw, on_name):
            blocks.append((t0, t1, load))
    blocks.sort()
    if not blocks:
        print('[segment] n-back: no block markers found.')
        return {}

    mods = [_token_modality(raw, t0, t1, load) for t0, t1, load in blocks]
    if any(m is None for m in mods):
        print('[segment] no stimulus markers in some blocks; falling back to '
              'the longest-pause split for all blocks.')
        mods = _split_by_modality(blocks)

    out, count = {}, {}
    for (t0, t1, load), mod in zip(blocks, mods):
        i = count.get((mod, load), 0)
        count[(mod, load)] = i + 1
        out[(mod, load, i)] = raw.copy().crop(tmin=t0,
                                              tmax=min(t1, raw.times[-1]))
    for (mod, load), n in sorted(count.items()):
        print(f'[segment] {mod} {load}: {n} block(s)')
    return out


def _split_by_modality(blocks):
    """Label time-ordered n-back blocks with the two modalities, splitting at
    the longest pause between one block's end and the next block's start."""
    first, second = cfg.NBACK_MODALITY_ORDER
    if len(blocks) < 2:
        return [first] * len(blocks)
    gaps = [blocks[k + 1][0] - blocks[k][1] for k in range(len(blocks) - 1)]
    cut = int(np.argmax(gaps)) + 1
    print(f'[segment] n-back split at the longest pause ({gaps[cut - 1]:.0f} s):'
          f' first {cut} block(s) -> {first}, '
          f'last {len(blocks) - cut} -> {second}')
    if 2 * cut != len(blocks):
        print(f'[segment] WARNING: the split is uneven ({cut} vs '
              f'{len(blocks) - cut} blocks). Check the block start times in '
              f'log.txt against the task order.')
    return [first] * cut + [second] * (len(blocks) - cut)


def available_conditions(raw):
    """List which conditions are actually present in this recording."""
    present = []
    for label, on_name in cfg.CONDITION_MARKERS.items():
        if _marker_times(raw, on_name):
            present.append(label)
    for on_name in ('trc_block0back_ON', 'trc_block2back_ON'):
        if _marker_times(raw, on_name):
            present.append(on_name)
    return present
