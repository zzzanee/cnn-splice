#!/usr/bin/env python3
"""One-shot verification and compact evidence export; refuses existing output."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as r


def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as f:
        f.write(json.dumps(value, indent=2)+'\n' if not isinstance(value, str) else value)


def main():
    out = HERE/'evidence'
    out.mkdir(exist_ok=False)
    entries, models, checks, metrics, regional = [], [], [], [], []
    for stage in ['repeat', 'controls']:
        root = r.ROOT/stage
        for entry in json.loads((root/'entries.json').read_text()):
            entry['stage'] = stage
            entries.append(entry)
            metrics.extend(dict(row, stage=stage, candidate=entry['name']) for row in entry['metrics'])
            regional.extend(dict(row, stage=stage, candidate=entry['name']) for row in r.g.read_csv(
                root/'assessment'/entry['name']/'assess/regional_metrics.csv'))
    original_source = out/'head_train_cnn.py'
    write(original_source, subprocess.check_output(['git','show','HEAD:scripts/train_cnn.py'], text=True))
    original = r.module('head_trainer_v004', original_source)
    torch = r.old.torch
    torch.set_num_threads(1)
    sequences = ['ACGT'*80, 'A'*320, 'G'*320, 'TGCA'*80]
    batch = torch.from_numpy(r.t.encode_sequences(sequences, 320))
    seen = set()
    for entry in entries:
        bundle = Path(entry['bundle'])
        if bundle in seen: continue
        seen.add(bundle)
        model, info = r.t.load_bundle(bundle, torch.device('cpu'))
        policy = r.old.s.load_threshold_policy(Path(entry['thresholds']), bundle, info)
        parameter_count = sum(p.numel() for p in model.parameters())
        assert parameter_count == 42531
        weights = torch.load(bundle/'weights.pt', map_location='cpu', weights_only=True)
        eager = r.t.make_model('residual', 320).eval()
        eager.load_state_dict(weights['model_state_dict'])
        with torch.no_grad():
            a, b = model(batch), eager(batch)
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
        if 'scanner_pilot_v001' in str(bundle):
            historical, _ = original.load_bundle(bundle, torch.device('cpu'))
            with torch.no_grad(): c = historical(batch)
            assert torch.equal(a, c)
        else:
            assert info['test_metrics']['test_evaluated'] is False
            assert info['training']['loss']['name'] == 'cross-entropy'
            assert info['training']['checkpoint_selection'] == 'window_validation_macro_f1'
        checks.append({'bundle': str(bundle), 'parameters': parameter_count,
                       'reload_parity_max_abs': float((a-b).abs().max()),
                       'old_loader_bit_identical': 'scanner_pilot_v001' in str(bundle),
                       'normal_threshold_loader_passed': True, 'test_evaluated': info['test_metrics'].get('test_evaluated')})
        models.append({'stage': entry['stage'], 'name': entry['name'], 'parameters': parameter_count,
                       'model': str(bundle/'model.ts'), 'model_sha256': digest(bundle/'model.ts'),
                       'metadata': str(bundle/'metadata.json'), 'metadata_sha256': digest(bundle/'metadata.json'),
                       'thresholds': entry['thresholds'], 'thresholds_sha256': digest(entry['thresholds']),
                       'weights': str(bundle/'weights.pt'), 'weights_sha256': digest(bundle/'weights.pt'),
                       'bundle_bytes': sum(p.stat().st_size for p in bundle.rglob('*') if p.is_file()),
                       'epochs': len(r.g.read_csv(bundle/'training_history.csv'))})
    for filename, rows in [('metrics.csv', metrics), ('regional_metrics.csv', regional)]:
        with (out/filename).open('x', newline='') as f:
            writer = csv.DictWriter(f, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write(out/'models.json', models)
    write(out/'verification.json', checks)
    recommendation = Path('results/scanner_pilot_v001/within/models/c_briggsae/CGC2/residual_w160_s42')
    threshold = Path('experiments/scanner_pilot_v001/evidence/within_selected_thresholds.json')
    write(out/'unchanged_recommendation.json', {str(p):digest(p) for p in
          [recommendation/'model.ts', recommendation/'metadata.json', threshold]})
    # New immutable large outputs hashed once here; CSV identities already recorded use those.
    known = {str(r.ROOT/'controls'/f'{name}_controlled.csv'): row['sha256']
             for name, row in json.loads((r.ROOT/'controls/controlled_cohorts.json').read_text())['rows'].items()}
    index = {}
    for p in r.ROOT.rglob('*'):
        if p.is_file() and '/jobs/' not in str(p):
            index[str(p)] = {'bytes':p.stat().st_size, 'sha256':known[str(p)] if str(p) in known else digest(p)}
    write(out/'artifact_index.json', index)
    print('Verified', len(models), 'normal bundles; parameter counts, weight/reload parity, policies, no new test scoring.')
    print('New result artifact bytes', sum(p.stat().st_size for p in r.ROOT.rglob('*') if p.is_file()))
    print('Unchanged recommendation:', json.dumps(json.loads((out/'unchanged_recommendation.json').read_text()), indent=2))
    print('Controls descriptive mean F1 .125 minus .25:', statistics.mean(
          row['f1_all_annotated'] for row in entries[-2]['metrics'] if row['stratum']=='all') - statistics.mean(
          row['f1_all_annotated'] for row in entries[-1]['metrics'] if row['stratum']=='all'))


if __name__ == '__main__': main()
