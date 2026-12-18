"""Experimental both-strand scanner using anchored batches or true dense chunks."""
from collections import Counter
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from scan_cnn import anchored_window, reverse_complement, canonical_motifs
from train_cnn import encode_sequences


def eligible(sequence, radius=160):
    """Return full 2*radius ACGT eligibility in transcription coordinates."""
    n = len(sequence)
    mask = np.zeros(n, dtype=bool)
    if radius < 1:
        raise ValueError('Radius must be positive')
    if n < 2*radius:
        return mask
    invalid = np.fromiter((c not in 'ACGT' for c in sequence), dtype=np.int64, count=n)
    prefix = np.r_[0, invalid.cumsum()]
    j = np.arange(radius, n-radius+1)
    mask[j] = prefix[j+radius] == prefix[j-radius]
    return mask


def encode_context(sequence):
    """Encode bounded dense context; ambiguity is zero, affected outputs excluded."""
    letters = np.frombuffer(sequence.encode('ascii'), dtype='S1')
    return torch.from_numpy((letters[None, :] == np.array(list('ACGT'), dtype='S1')[:, None]).astype('float32'))


def scan(model, info, sequence, chrom='query', start=1, end=None, device='cpu', batch_size=128, core=1024, coverage_radius=None):
    """Return exhaustive shared-policy scores, motifs and complete coverage counts.

    Parameters
    ----------
    sequence : str
        Full reference record, or a cropped pasted query; never repaired/padded.
    start, end : int
        Original 1-based inclusive requested coordinates in this sequence.
    core : int
        Dense emitted chunk size, a positive multiple of the model grid.

    Returns
    -------
    tuple[pandas.DataFrame, dict]
        Scored original strand-positions and excluded-position counts. No model
        loading, threshold selection or disk I/O occurs here.
    """
    if not isinstance(sequence, str) or not sequence:
        raise ValueError('Expected nonempty DNA text')
    sequence = sequence.upper()
    if any(c not in 'ACGTRYMKBDHVNSW' for c in sequence):
        raise ValueError('Unsupported DNA symbol')
    n = len(sequence)
    radius = (info['length'] or 320)//2
    shared_radius = max(radius, coverage_radius or 160)
    end = n if end is None else end
    if not 1 <= start <= end <= n or batch_size < 1 or core < 1 or core % info['grid']:
        raise ValueError('Invalid region, batch or dense grid')
    # shortcut: this function retains requested scores; batch regions for genome-scale callers.
    rows, counts = [], Counter()
    model.eval()
    with torch.inference_mode():
        for strand in ('+', '-'):
            oriented = sequence if strand == '+' else reverse_complement(sequence)
            lo, hi = (start - 1, end) if strand == '+' else (n - end, n - start + 1)
            context_start = max(0, lo-shared_radius)
            context_end = min(n, hi+shared_radius-1)
            good = eligible(oriented[context_start:context_end],shared_radius)[lo-context_start:hi-context_start]
            requested = np.arange(lo, hi)
            selected = requested[good]
            counts['requested_strand_positions'] += hi-lo
            counts['scored_strand_positions'] += len(selected)
            boundary = (requested < shared_radius) | (requested > n-shared_radius)
            counts['sequence_end'] += int(boundary.sum())
            counts['ambiguous'] += int((~good & ~boundary).sum())
            if info['length'] is not None:
                outputs = []
                for at in range(0, len(selected), batch_size):
                    ids = selected[at:at+batch_size]
                    windows = [oriented[j-radius:j+radius] for j in ids]
                    x = torch.from_numpy(encode_sequences(windows, 2*radius)).to(device)
                    outputs.append(model(x).softmax(1).cpu().numpy())
                scores = np.concatenate(outputs) if outputs else np.empty((0, 3))
            else:
                outputs, ids_all = [], []
                # All context starts preserve the full oriented-record grid.
                for chunk_start in range((lo // core)*core, hi, core):
                    ids = selected[(selected >= chunk_start) & (selected < chunk_start+core)]
                    if not len(ids):
                        continue
                    left = max(0, ((chunk_start-160)//info['grid'])*info['grid'])
                    right = min(n, chunk_start+core+160)
                    x = encode_context(oriented[left:right]).unsqueeze(0).to(device)
                    outputs.append(model(x).softmax(1)[0, :, torch.as_tensor(ids-left, device=device)].T.cpu().numpy())
                    ids_all.append(ids)
                scores = np.concatenate(outputs) if outputs else np.empty((0, 3))
                actual_ids = np.concatenate(ids_all) if ids_all else np.array([], dtype=int)
                assert np.array_equal(actual_ids, selected)
            for j, values in zip(selected, scores):
                position = int(j+1 if strand == '+' else n-j)
                donor, acceptor = canonical_motifs(sequence, position, strand)
                rows.append((chrom, strand, position, *map(float, values), bool(donor), bool(acceptor)))
    frame = pd.DataFrame(rows, columns=['chrom','strand','position','score_none','score_donor','score_acceptor','donor_canonical','acceptor_canonical'])
    if not frame.empty and not np.isfinite(frame[['score_none','score_donor','score_acceptor']].to_numpy()).all():
        raise ValueError('Nonfinite scanner scores')
    return frame.sort_values(['chrom','strand','position']).reset_index(drop=True), dict(counts)


def assemble_calls(scores, policy):
    """Assemble exact coordinate calls at balanced and recall-target thresholds."""
    calls = []
    for profile in ('balanced', 'sensitive'):
        for label in ('donor', 'acceptor'):
            threshold = policy[profile][label]['threshold']
            if threshold is not None:
                for row in scores.loc[scores[f'score_{label}'].ge(threshold)].itertuples():
                    calls.append(dict(chrom=row.chrom, strand=row.strand, position=row.position,
                                      label=label, profile=profile, score=getattr(row, f'score_{label}')))
    return calls
