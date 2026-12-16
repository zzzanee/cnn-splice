"""Synthetic checks for the FASTA/GFF3-to-model orchestrator."""

import json
from pathlib import Path
import random
import subprocess
import sys

import pytest


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import build_model
    return build_model


@pytest.fixture
def inputs(tmp_path):
    rng = random.Random(42)
    genome = tmp_path / 'genome.fa'
    genome.write_text(''.join(
        f'>chr{i}\n' + ''.join(rng.choices('ACGT', k=2000)) + '\n' for i in range(3)))
    annotation = tmp_path / 'annotation.gff'  # Content, not suffix, determines format.
    lines = ['##gff-version 3']
    for i in range(3):
        for j, start in enumerate((101, 601)):
            ident = f't{i}_{j}'
            lines.extend([
                f'chr{i}\ttest\tmRNA\t{start}\t{start + 299}\t.\t+\t.\tID={ident}',
                f'chr{i}\ttest\texon\t{start}\t{start + 99}\t.\t+\t.\tParent={ident}',
                f'chr{i}\ttest\texon\t{start + 200}\t{start + 299}\t.\t+\t.\tParent={ident}',
            ])
    annotation.write_text('\n'.join(lines) + '\n')
    return ['--genome', str(genome), '--annotation', str(annotation),
            '--genome-id', 'synthetic', '--species-name', 'Synthetic species',
            '--assembly-id', 'v1', '--model-version', 'cnn_v001',
            '--output-dir', str(tmp_path / 'artifacts'), '--device', 'cpu',
            '--window', '8', '--epochs', '1']


@pytest.mark.parametrize('prepare_only', [False, True])
def test_end_to_end(pipeline, inputs, prepare_only):
    argv = inputs + (['--prepare-only'] if prepare_only else [])
    manifest_path = pipeline.main(argv)
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == ('prepared' if prepare_only else 'complete')
    assert manifest['dataset_sha256'] == pipeline.train_cnn.file_sha256(Path(manifest['outputs']['dataset']))
    frame, _ = pipeline.train_cnn.load_training_table(Path(manifest['outputs']['dataset']))
    assert frame.species_id.eq('synthetic').all()
    assert frame.assembly_id.eq('v1').all()
    assert manifest['inputs']['genome']['sha256']
    bundle = Path(manifest['outputs']['bundle'])
    assert (bundle / 'model.ts').exists() is not prepare_only
    if not prepare_only:
        model, info = pipeline.train_cnn.load_bundle(bundle, pipeline.train_cnn.select_device('cpu'))
        assert info['input']['sequence_length'] == 16
        assert model is not None
    original = manifest_path.read_bytes()
    with pytest.raises(FileExistsError):
        pipeline.main(argv)
    assert manifest_path.read_bytes() == original


@pytest.mark.parametrize('content', [
    '##gff-version 2\n',
    'chr1\ttest\texon\t1\t10\t.\t+\t.\tgene_id "g"; transcript_id "t";\n',
    '# empty annotation\n',
])
def test_reject_unsupported_annotations(pipeline, tmp_path, content):
    path = tmp_path / 'annotation.gff'
    path.write_text(content)
    with pytest.raises(ValueError):
        pipeline.validate_gff3(path)


def test_failure_manifest(pipeline, inputs, monkeypatch):
    def fail(_args):
        raise RuntimeError('synthetic dataset failure')
    monkeypatch.setattr(pipeline.build_dataset, 'main', fail)
    with pytest.raises(RuntimeError, match='synthetic dataset failure'):
        pipeline.main(inputs)
    root = Path(inputs[inputs.index('--output-dir') + 1])
    manifest = json.loads(next(root.rglob('manifest.json')).read_text())
    assert manifest['status'] == 'failed'
    assert manifest['failed_stage'] == 'building_dataset'
    assert 'synthetic dataset failure' in manifest['error']
    assert not Path(manifest['outputs']['bundle']).exists()


def test_invalid_settings_leave_no_outputs(pipeline, inputs):
    with pytest.raises(SystemExit):
        pipeline.main(inputs + ['--epochs', '0'])
    root = Path(inputs[inputs.index('--output-dir') + 1])
    assert not root.exists()


@pytest.mark.parametrize('suffix', ['', '_run', '_pipeline'])
def test_existing_outputs_block_build(pipeline, inputs, suffix, monkeypatch):
    args = pipeline.parse_args(inputs)
    existing = args.output_dir / args.genome_id / args.assembly_id / (args.model_version + suffix)
    existing.mkdir(parents=True)
    marker = existing / 'keep.txt'
    marker.write_text('preserve me')

    def unexpected_build(_args):
        pytest.fail('Dataset construction must not start when an output exists')
    monkeypatch.setattr(pipeline.build_dataset, 'main', unexpected_build)
    with pytest.raises(FileExistsError):
        pipeline.run_pipeline(args)
    assert marker.read_text() == 'preserve me'


def test_training_failure_preserves_dataset(pipeline, inputs, monkeypatch):
    def fail(_args):
        raise RuntimeError('synthetic training failure')
    monkeypatch.setattr(pipeline.train_cnn, 'run_training', fail)
    with pytest.raises(RuntimeError, match='synthetic training failure'):
        pipeline.main(inputs)
    root = Path(inputs[inputs.index('--output-dir') + 1])
    manifest = json.loads(next(root.rglob('manifest.json')).read_text())
    assert manifest['failed_stage'] == 'training'
    assert manifest['status'] == 'failed'
    assert Path(manifest['outputs']['dataset']).is_file()
    assert manifest['dataset_sha256']


def test_cli_from_another_directory(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'build_model.py'
    result = subprocess.run([sys.executable, str(script), '--help'], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert '--prepare-only' in result.stdout
