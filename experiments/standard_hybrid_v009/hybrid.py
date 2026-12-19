"""Experiment-only exact-context router. No training or default scanner changes."""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE/'experiments/standard_methodology_v006'))
import common as c
from scan_cnn import canonical_motifs, reverse_complement

np, pd, torch = c.np, c.pd, c.torch
PROFILES = ('balanced', 'recall70', 'recall80', 'recall90', 'recall95')


def routes(sequence, use_long=True):
    """0=end, 1=ambiguity, 2=short, 3=long, in transcript coordinates."""
    n = len(sequence)
    j = np.arange(n)
    short = c.eligible(sequence, 160)
    long = c.eligible(sequence, 640)
    route = np.where((j < 160) | (j > n-160), 0, 1).astype(np.uint8)
    route[short] = 2
    if use_long:
        route[long] = 3
    assert np.array_equal(route >= 2, short)
    return route


def request(models, policies, sequence, device='mps', use_long=True, batch_size=128):
    """Complete both-strand request; execute only the assigned exact windows."""
    if not isinstance(sequence, str) or not sequence:
        raise ValueError('Expected nonempty DNA text')
    sequence = sequence.upper()
    if any(b not in 'ACGTRYMKBDHVNSW' for b in sequence) or batch_size < 1:
        raise ValueError('Unsupported DNA symbol or batch size')
    n = len(sequence)
    rows, excluded = [], []
    executed = {'short': 0, 'long': 0}
    with torch.inference_mode():
        for strand in ('+', '-'):
            oriented = sequence if strand == '+' else reverse_complement(sequence)
            route = routes(oriented, use_long)
            for code, branch, radius in ((2, 'short', 160), (3, 'long', 640)):
                ids = np.flatnonzero(route == code)
                executed[branch] += len(ids)
                for at in range(0, len(ids), batch_size):
                    batch = ids[at:at+batch_size]
                    windows = [oriented[j-radius:j+radius] for j in batch]
                    x = torch.from_numpy(c.encode_sequences(windows, 2*radius)).to(device)
                    scores = models[branch](x).softmax(1).cpu().numpy()
                    if scores.shape != (len(batch), 3) or not np.isfinite(scores).all():
                        raise ValueError('Invalid model scores')
                    for j, values in zip(batch, scores):
                        position = int(j+1 if strand == '+' else n-j)
                        donor, acceptor = canonical_motifs(sequence, position, strand)
                        long_reason = 'eligible' if code == 3 else ('sequence_end' if j < 640 or j > n-640 else 'ambiguous')
                        rows.append((strand, position, branch, long_reason, float(values[1]), float(values[2]), bool(donor), bool(acceptor)))
            for j in np.flatnonzero(route < 2):
                excluded.append(dict(strand=strand, position=int(j+1 if strand == '+' else n-j),
                                     reason='sequence_end' if route[j] == 0 else 'ambiguous'))
    frame = pd.DataFrame(rows, columns=['strand', 'position', 'branch', 'long_reason', 'score_donor', 'score_acceptor', 'donor_canonical', 'acceptor_canonical'])
    frame = frame.sort_values(['strand', 'position']).reset_index(drop=True)
    calls = []
    for profile in PROFILES:
        for branch in ('short', 'long'):
            subset = frame.loc[frame.branch == branch]
            for label in c.LABELS:
                threshold = policies[branch][profile][label]
                if threshold is not None:
                    calls.extend(dict(strand=r.strand, position=int(r.position), branch=branch, profile=profile,
                                      label=label, score=float(getattr(r, 'score_'+label)), threshold=threshold)
                                 for r in subset.loc[subset['score_'+label] >= threshold].itertuples())
    coverage = dict(requested_strand_positions=2*n, scored_strand_positions=len(frame),
                    executed_windows=executed, sequence_end=sum(r['reason'] == 'sequence_end' for r in excluded),
                    ambiguous=sum(r['reason'] == 'ambiguous' for r in excluded), excluded=excluded)
    assert len(frame) == sum(executed.values()) and not frame.duplicated(['strand', 'position']).any()
    return frame, calls, coverage
