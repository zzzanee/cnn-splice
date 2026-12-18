"""Shared models keep standalone TorchScript inference and validation-only selection."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

SPEC = importlib.util.spec_from_file_location('architecture_trainer', Path(__file__).resolve().parents[1] / 'scripts/train_cnn.py')
trainer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trainer)


@pytest.mark.parametrize('architecture', ['cnn', 'residual', 'bigru'])
@pytest.mark.parametrize('radius', [20, 40, 80, 160])
def test_forward_backward_and_script_reload(architecture, radius, tmp_path):
    trainer.seed_training(1)
    model = trainer.make_model(architecture, 2 * radius)
    inputs = torch.randn(2, 4, 2 * radius)
    logits = model(inputs)
    assert logits.shape == (2, 3) and torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    path = tmp_path / 'model.ts'
    torch.jit.script(model).save(str(path))
    restored = torch.jit.load(str(path))
    torch.testing.assert_close(model(inputs), restored(inputs))


@pytest.mark.parametrize('architecture,length', [('missing', 80), ('cnn', 0), ('bigru', 3), ('residual', 2.0)])
def test_invalid_model_settings(architecture, length):
    with pytest.raises(ValueError):
        trainer.make_model(architecture, length)


@pytest.mark.parametrize('mode', ['--validation-only', '--withhold-test'])
@pytest.mark.parametrize('loss', ['cross-entropy', 'focal'])
def test_validation_only_does_not_score_test(tmp_path, monkeypatch, mode, loss):
    import pandas as pd
    import random
    rng = random.Random(7)
    frame = pd.DataFrame([{'chrom': chrom, 'label': label, 'strand': '+', 'position': i + 1,
                           'sequence': ''.join(rng.choices('ACGT', k=40))}
                          for chrom in ['a', 'b', 'c'] for i, label in enumerate(trainer.LABEL_ORDER)])
    features = tmp_path / 'features.csv'
    frame.to_csv(features, index=False)
    split = tmp_path / 'split.json'
    trainer.write_json(split, {'test': ['c'], 'validation': ['b']})
    original = trainer.collect_probabilities

    def validation_only(model, loader, device):
        assert set(loader.dataset.sequences) == set(frame.loc[frame.chrom.eq('b'), 'sequence'])
        return original(model, loader, device)

    monkeypatch.setattr(trainer, 'collect_probabilities', validation_only)
    args = trainer.parse_args(['--train', mode, '--features', str(features),
                               '--split-file', str(split), '--output-dir', str(tmp_path / 'out'),
                               '--epochs', '1', '--architecture', 'residual', '--device', 'cpu',
                               '--loss', loss, '--save-epoch-weights'])
    trainer.run_training(args)
    bundle, run = trainer.training_paths(args)
    if mode == '--validation-only':
        assert not bundle.exists()
        metrics = json.loads((run / 'validation_metrics.json').read_text())
        assert metrics['test_evaluated'] is False
    else:
        _, info = trainer.load_bundle(bundle, torch.device('cpu'))
        assert info['test_metrics'] == {'test_evaluated': False}
        assert info['training']['loss'] == {'name': loss, 'gamma': 2.0 if loss == 'focal' else None}
        assert info['training']['checkpoint_selection'] == 'window_validation_macro_f1'
    checkpoint = torch.load(run / 'epoch_001.pt', weights_only=True)
    selected = torch.load(run / 'best_weights.pt', weights_only=True)
    assert checkpoint['epoch'] == 1
    for key, value in checkpoint['model_state_dict'].items():
        torch.testing.assert_close(value, selected['model_state_dict'][key], rtol=0, atol=0)
    config = json.loads((run / 'run_config.json').read_text())
    assert config['model_construction']['name'] == 'residual'
    assert config['split_file_sha256'] == trainer.file_sha256(split)
