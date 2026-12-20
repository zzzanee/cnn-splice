"""Aligned seed averaging and error overlap; no training or deployment code."""
import numpy as np


def aligned_mean(arrays):
    if not arrays:
        raise ValueError('No members')
    first = arrays[0]
    for a in arrays:
        for key in ('position', 'strand', 'truth', 'canonical'):
            if not np.array_equal(a[key], first[key]):
                raise ValueError(f'Member alignment mismatch: {key}')
        if a['scores'].shape != (len(first['position']), 2) or not np.isfinite(a['scores']).all():
            raise ValueError('Invalid member scores')
        if len(set(zip(a['position'].tolist(), a['strand'].tolist()))) != len(a['position']):
            raise ValueError('Duplicate member IDs')
    base = first['scores'].astype(np.float64)
    mean = base + np.mean([a['scores'].astype(np.float64)-base for a in arrays], axis=0)
    return {**first, 'scores': mean}


def query_masks(position, strand, start, length):
    offset = (np.asarray(position)-start) % length
    j = np.where(strand, length-1-offset, offset)
    # Distance to half-open query boundaries matches exact [j-r:j+r] context.
    distance = np.minimum(j, length-j)
    short = distance >= 160
    long = distance >= 640
    return short, long, distance


def overlap_counts(truth, calls, eligible):
    truth, calls, eligible = np.asarray(truth, bool), np.asarray(calls, bool), np.asarray(eligible, bool)
    if calls.shape != (len(truth), 3) or eligible.shape != truth.shape:
        raise ValueError('Mismatched overlap shapes')
    count = calls.sum(axis=1)
    return dict(annotation_by_recovered_seeds=np.bincount(count[eligible & truth], minlength=4).tolist(),
                unmatched_by_calling_seeds=np.bincount(count[eligible & ~truth], minlength=4).tolist(),
                unscored_annotations=int((~eligible & truth).sum()),
                unscored_positions=int((~eligible).sum()),
                eligible_positions=int(eligible.sum()), eligible_annotations=int((eligible & truth).sum()))
