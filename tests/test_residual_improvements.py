"""Focused checks for opt-in residual experiment reproduction capabilities."""
import importlib.util
import inspect
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import train_cnn as t
import train_multi as multi
import build_dataset as d
import scan_cnn as s


def test_focal_gamma_zero_and_gradients():
    torch.manual_seed(1)
    logits = torch.randn(9, 3, dtype=torch.double, requires_grad=True)
    targets = torch.arange(9) % 3
    ce = torch.nn.functional.cross_entropy(logits, targets)
    focal = t.focal_loss(logits, targets, 0)
    torch.testing.assert_close(focal, ce, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(focal, logits)[0], torch.autograd.grad(ce, logits)[0])
    assert torch.autograd.gradcheck(lambda x: t.focal_loss(x, targets, 2), (logits,))


@pytest.mark.parametrize('gamma', [0, 2, .5])
def test_focal_extreme_logits(gamma):
    logits = torch.tensor([[10000., -10000., 0.], [10000., -10000., 0.]], requires_grad=True)
    loss = t.focal_loss(logits, torch.tensor([0, 1]), gamma)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize('gamma', [-1, float('nan'), float('inf')])
def test_focal_invalid(gamma):
    with pytest.raises(ValueError): t.focal_loss(torch.zeros(1, 3), torch.tensor([0]), gamma)
    with pytest.raises(SystemExit): t.parse_args(['--loss','focal','--focal-gamma',str(gamma)])


def test_cli_defaults_and_multi_plumbing():
    assert t.parse_args([]).loss == 'cross-entropy'
    with pytest.raises(SystemExit): t.parse_args(['--focal-gamma','0'])
    args = multi.parse_args(['per-species','--table','x','--prepared-dir','x','--model-version','v',
                             '--loss','focal','--focal-gamma','0','--save-epoch-weights','--withhold-test'])
    training = multi.training_args(args,'x','X','X')
    assert training.loss == 'focal' and training.focal_gamma == 0
    assert training.save_epoch_weights and training.withhold_test


@pytest.mark.parametrize('count,near,hard', [(80,.125,.5), (3,.5,.5), (7,0,.5), (7,1,0)])
def test_smaller_quota_reproducibility_and_truth_exclusion(count, near, hard):
    rng = random.Random(3)
    genome = {'X': SeqRecord(Seq(''.join(rng.choices('ACGT', k=5000))), id='X')}
    # Both classes/strands, including anchors whose context cannot be positive.
    truth = {('X',strand,p) for strand in ('+','-') for p in (1,100,110,2000,4999)}
    def sample():
        return d.generate_negative_examples(genome,set(),truth,count,8,random.Random(42),
                    hard_negative_fraction=hard,negative_policy='near-boundary',near_boundary_fraction=near)
    rows = sample()
    assert rows == sample() and len(rows) == count
    n_hard=round(count*hard); n_near=min(count-n_hard,round(count*near))
    assert sum(r['negative_type']=='near_boundary' for r in rows)==n_near
    assert sum(r['negative_type']=='background' for r in rows)==count-n_hard-n_near
    assert not {(r['chrom'],r['strand'],r['position']) for r in rows} & truth
    assert all(len(r['sequence'])==16 and set(r['sequence'])<=set('ACGT') for r in rows)


@pytest.mark.parametrize('near', [-.1, 1.1, float('nan'), float('inf')])
def test_invalid_quota(near):
    with pytest.raises(ValueError): d.validate_sampling_quota('near-boundary',.5,near)
