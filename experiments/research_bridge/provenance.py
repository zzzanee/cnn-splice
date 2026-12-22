"""Read-only R01 identity inventory. Does not open scores or reserved resources."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

BASE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = BASE / 'results/research_bridge'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def relative(path):
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.relative_to(BASE).as_posix()
    except ValueError:
        # Only the three explicitly permitted sibling paths reach this function.
        return '../splice-finder/' + path.relative_to(BASE.parent / 'splice-finder').as_posix()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def collect():
    records, missing, mismatches = {}, [], []

    def check(path, expected=None, role='input', required=True):
        path = Path(path)
        if not path.is_absolute():
            path = BASE / path
        key = relative(path)
        if not path.is_file():
            missing.append(dict(path=key, role=role, required=required, expected_sha256=expected))
            return None
        actual = sha(path)
        if expected is not None and expected != actual:
            mismatches.append(dict(path=key, expected_sha256=expected, actual_sha256=actual))
        records[key] = dict(sha256=actual, bytes=path.stat().st_size, role=role,
                            expected_sha256=expected, verified=expected == actual if expected else None)
        return actual

    for stage in ('foundation_evaluation', 'foundation_errors', 'foundation_data', 'foundation_runtime'):
        directory = BASE / 'experiments' / stage
        check(directory / 'completion.json', role='completed handoff')
        completion = load(directory / 'completion.json')
        if not completion['completed']:
            raise ValueError(f'Incomplete parent: {stage}')
        for path, digest in completion['output_sha256'].items():
            check(path, digest, 'completed output')
        recipe = load(directory / 'recipe.json')
        check(recipe['parent_recipe_path'], recipe['parent_recipe_sha256'], 'parent chain')
        if recipe['decision'] != 'retain':
            raise ValueError(f'Unexpected parent decision: {stage}')
    inherited = load(BASE / 'experiments/foundation_evaluation/verification.json')['hashes']
    check('experiments/foundation_evaluation/metrics.py', role='reused F01 metric definitions')
    panel_path = BASE / 'experiments/standard_methodology_v006/panel_manifest.json'
    freeze = load(BASE / 'experiments/standard_hybrid_v009/manifest.json')
    # Only R01's required exposed assessment arrays and identities, not other species or reserves.
    freeze_path = BASE / 'experiments/standard_hybrid_v009/manifest.json'
    check(freeze_path, inherited[str(freeze_path)], 'historical score freeze bound by F01')
    review_path = BASE / 'experiments/standard_hybrid_v009/continuation/recipe.json'
    check(review_path, inherited[str(review_path)], 'v009b handoff bound by F01')
    review = load(review_path)
    check(review['artifact_manifest_path'], review['artifact_manifest_sha256'], 'matched comparison freeze')
    for filename in ('recipe.json',):
        path = BASE / 'experiments/standard_methodology_v006' / filename
        check(path, inherited[str(path)], 'exact original training recipe')
    for filename in ('train.csv', 'train_mined.csv', 'validation.csv', 'mining/manifest.json',
                     'mining/replacements.csv', 'mining/independent_contamination_audit.json'):
        path = BASE / 'results/standard_methodology_v006' / filename
        check(path, inherited[str(path)], 'frozen B01-B03 data/control identity')
    for role in ('tune', 'select', 'assessment'):
        for region in range(3):
            path = BASE / f'results/standard_methodology_v006/panels/{role}_{region}.npz'
            check(path, inherited[str(path)], 'existing exposed role/eligibility identity')
    for filename in ('scripts/train_cnn.py', 'experiments/model_comparison_v005/models.py',
                     'experiments/standard_methodology_v006/run.py',
                     'experiments/standard_methodology_v006/prepare.py'):
        check(filename, role='current training implementation; later execution must verify compatibility')
    check(panel_path, freeze['frozen_hashes'][str(panel_path)], 'panel/coordinate contract')
    panel = load(panel_path)
    expected_reference = dict(genome='739d1fb774ef9f5a2de12fd16de3e559201d00d69502b7013d820584d9369220',
                              annotation='8d5ee9ffb5d33868b28f9c4471dacf6d014139dc04563cac2836cf4e96455544')
    continuity = {}
    for name, filename in [('genome', 'genome.fna'), ('annotation', 'annotation.gff3')]:
        local = check(BASE / 'data/c_elegans' / filename, expected_reference[name], 'local reference')
        sibling = check(BASE.parent / 'splice-finder/data/raw' / filename, role='permitted sibling reference', required=False)
        continuity[name] = dict(local_sha256=local, sibling_sha256=sibling,
                                byte_identical=local == sibling if sibling else None)
    check(BASE.parent / 'splice-finder/README.md', role='reported NCBI assembly, not annotation release', required=False)
    for seed, entries in freeze['paths'].items():
        for name, entry in entries.items():
            artifact, evaluation = Path(entry['artifact']), Path(entry['evaluation'])
            for filename in ('metadata.json', 'weights.pt', 'model.ts'):
                path = artifact / filename
                check(path, freeze['frozen_hashes'][str(path)], f'{name} seed{seed} artifact')
            path = evaluation / 'policy.json'
            check(path, entry['policy_sha256'], f'{name} seed{seed} original policy')
            metadata, policy = load(artifact / 'metadata.json'), load(path)
            if metadata['model_sha256'] != entry['model_sha256'] or policy['model_sha256'] != entry['model_sha256']:
                raise ValueError(f'Model-policy mismatch: {seed}/{name}')
            if sha(artifact / 'weights.pt') != metadata['weights_sha256']:
                raise ValueError(f'Weight-metadata mismatch: {seed}/{name}')
            if metadata['length'] != (1280 if name == 'long' else 320):
                raise ValueError(f'Input length mismatch: {seed}/{name}')
            for region in range(3):
                path = evaluation / f'assessment_{region}.npz'
                check(path, freeze['frozen_hashes'][str(path)], f'{name} seed{seed} assessment saved scores')
    # Preserve relative path mappings for every model, policy and score file.
    paths = {seed: {name: {**entry, 'artifact': relative(entry['artifact']),
                          'evaluation': relative(entry['evaluation'])} for name, entry in entries.items()}
             for seed, entries in freeze['paths'].items()}
    result = dict(stage='research_bridge', passed=not mismatches and not any(x['required'] for x in missing),
                  source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=BASE, text=True).strip(),
                  environment=dict(python=sys.version, platform=platform.platform(),
                                   packages={name: importlib.metadata.version(name) for name in
                                             ('numpy', 'pandas', 'torch', 'scikit-learn', 'biopython', 'pytest')}),
                  source_identity=dict(reported_assembly='NCBI WBcel235 GCF_000002985.6',
                                       chromosome=panel['chromosome'], annotation_release=None,
                                       provider_acquisition_record=None, continuity=continuity,
                                       limitation='README reports assembly; byte continuity does not authenticate provider, original filtering or annotation release'),
                  records=records, missing_inputs=missing, mismatches=mismatches, paths=paths,
                  panels=panel['panels'], coordinate_contract=panel['coordinate_contract'],
                  known_evidence_gaps=['Original provider/download record and upstream annotation release absent',
                                       'Original unfiltered upstream records not authenticated',
                                       'No orthogonal junction evidence, adjudicated negatives or independent same-species reserve established',
                                       'Historical environments incompletely locked; local artifact backup required'],
                  reserved_resources_opened=False)
    dump(HERE / 'provenance.json', result)
    print(json.dumps(dict(passed=result['passed'], files=len(records), missing=missing, mismatches=mismatches,
                          continuity=continuity), indent=2))
    if not result['passed']:
        raise ValueError('R01 identity verification blocked; no score replay permitted')
    return result


if __name__ == '__main__':
    collect()
