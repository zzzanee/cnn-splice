"""Offline checks for relocated checkouts and platforms without Unix telemetry."""

from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import scan_cnn as scan
import train_cnn as trainer


@pytest.mark.parametrize('script', sorted((ROOT / 'scripts').glob('*.py')), ids=lambda p: p.stem)
def test_cli_help_outside_checkout_without_resource(script, tmp_path):
    result = subprocess.run([
        sys.executable, '-c',
        "import runpy, sys; from pathlib import Path; "
        "sys.modules['resource'] = None; "
        "script = sys.argv[1]; sys.path.insert(0, str(Path(script).parent)); "
        "sys.argv = [script, '--help']; runpy.run_path(script, run_name='__main__')",
        str(script),
    ], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout


def test_revision_metadata_is_optional_and_checkout_relative(monkeypatch, tmp_path):
    monkeypatch.setattr(trainer, '__file__', str(tmp_path / 'scripts/train_cnn.py'))
    assert trainer.git_revision() is None
    (tmp_path / '.git').mkdir()

    def revision(command, **kwargs):
        assert command == ['git', 'rev-parse', 'HEAD']
        assert kwargs['cwd'] == tmp_path
        return 'revision\n'

    monkeypatch.setattr(trainer.subprocess, 'check_output', revision)
    assert trainer.git_revision() == 'revision'
    for error in (FileNotFoundError('git'), subprocess.CalledProcessError(128, 'git')):
        def unavailable(*args, **kwargs):
            raise error
        monkeypatch.setattr(trainer.subprocess, 'check_output', unavailable)
        assert trainer.git_revision() is None


def test_memory_telemetry_is_optional(monkeypatch):
    monkeypatch.setattr(scan, 'resource', None)
    assert scan.peak_process_memory_mib() is None
