"""Focused self-checks; run with pytest before scientific fits."""
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import supervise as s


@pytest.fixture(autouse=True)
def isolated_manifest(tmp_path, monkeypatch):
    (tmp_path/'manifest.json').write_text(json.dumps({'owned_jobs': [{'owned_pgid': -1}]}))
    monkeypatch.setattr(s, 'HERE', tmp_path)


def test_timeout_children_partial_logs(tmp_path):
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,time,signal; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
           "p=subprocess.Popen(['sleep','60']); print('child',p.pid,flush=True); time.sleep(60)"]
    state = s.run(cmd, tmp_path/'timeout', .5, interval=.1)
    assert state['status'] == 'limited' and state['stop_reason'] == 'timeout'
    assert not state['surviving_owned_pids']
    assert len(state['sampled_pids']) >= 2
    assert 'child' in (tmp_path/'timeout/output.log').read_text()
    assert json.loads((tmp_path/'timeout/state.json').read_text())['returncode'] != 0


def test_completion_failure_and_no_overwrite(tmp_path):
    assert s.run([sys.executable, '-c', 'print(42)'], tmp_path/'ok', 10, .1)['status'] == 'completed'
    assert json.loads((tmp_path/'manifest.json').read_text())['owned_jobs'] == [{'owned_pgid': -1}]
    assert s.run([sys.executable, '-c', 'raise SystemExit(7)'], tmp_path/'bad', 10, .1)['status'] == 'failed'
    with pytest.raises(FileExistsError):
        s.run(['true'], tmp_path/'ok', 10)


def test_fixed_validation_and_union_guard(tmp_path, monkeypatch):
    import run as r
    # One legacy train row conflicts only with a candidate's test negative.
    def frame(extra=False):
        rows = [('AAAA','donor','I','+',1), ('CCCC','acceptor','I','+',2),
                ('GGGG','none','I','+',3), ('TTTT','donor','X','+',1),
                ('ACAC','acceptor','X','+',2), ('GTGT','none','X','+',3),
                ('AACC','donor','V','+',1), ('CCAA','acceptor','V','+',2),
                ('GGTT','none','V','+',3)]
        if extra: rows.append(('GGGG','none','V','+',4))
        else: rows.append(('AGAG','none','I','+',4))
        # Every split must retain all three labels.
        if extra: rows.append(('AGAG','none','I','+',4))
        return pd.DataFrame(rows, columns=['sequence','label','chrom','strand','position'])
    monkeypatch.setattr(r.t, 'load_training_table', lambda p: (frame(p != r.old.LEGACY), 4))
    data = r.controls(tmp_path)
    audit = json.loads((tmp_path/'controlled_cohorts.json').read_text())
    assert audit['rows']['legacy']['train_removed'] == 1
    splits = {k:r.t.split_by_chromosome(pd.read_csv(p), ['V'], ['X']) for k,p in data.items()}
    r.validate_control_parts(splits)
    splits['quota125']['validation'] = splits['quota125']['validation'].iloc[:-1]
    with pytest.raises(AssertionError): r.validate_control_parts(splits)
