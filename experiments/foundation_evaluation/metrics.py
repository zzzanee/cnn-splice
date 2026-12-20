"""Development scorecard definitions; no threshold selection or scanner changes."""
import numpy as np
from sklearn.metrics import average_precision_score


def ranking(truth, scores, position, strand, mask=None):
    """AP and top-k; tied top-k scores use ascending (position, strand) IDs."""
    y, s, p, t = map(np.asarray, (truth, scores, position, strand))
    if not (y.ndim == s.ndim == p.ndim == t.ndim == 1 and len(y) == len(s) == len(p) == len(t)):
        raise ValueError('Mismatched score/identity shapes')
    if len(set(zip(p.tolist(), t.tolist()))) != len(p):
        raise ValueError('Duplicate strand-position IDs')
    if not np.isfinite(s).all():
        raise ValueError('Nonfinite scores')
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != y.shape:
            raise ValueError('Invalid eligibility mask')
        y, s, p, t = (a[mask] for a in (y, s, p, t))
    y = y.astype(bool)
    k = int(y.sum())
    order = np.lexsort((t, p, -s))
    hits = int(y[order[:k]].sum()) if k else None
    return dict(eligible_positions=len(y), reference_sites=k,
                ap=float(average_precision_score(y, s)) if k else None,
                top_k_hits=hits, top_k_hit_rate=hits/k if k else None)
