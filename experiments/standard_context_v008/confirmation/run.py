"""Scoped continuation using unchanged v008 training, scoring and supervision."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
# Resolve the supervisor before inherited training modules alter sys.path.
spec=importlib.util.spec_from_file_location('v008_confirmation_supervisor',PARENT/'supervise.py')
supervisor=importlib.util.module_from_spec(spec);spec.loader.exec_module(supervisor)
import study
r=study.r
BASE=study.BASE
PRIOR=study.ROOT
ROOT=PRIOR/'confirmation'
r.ROOT=ROOT
supervisor.parent.ROOT=ROOT
supervise=supervisor.run
original_sources=r.source_hashes


def sources():
    return dict(original_sources(),**{str(p.relative_to(BASE)):r.file_sha256(p) for p in list(HERE.glob('*.py'))+[HERE/'plan.md']})
r.source_hashes=sources


def prepare():
    ROOT.mkdir(exist_ok=True)
    audit=json.loads((PRIOR/'audit.json').read_text())
    protected=dict(audit['protected_hashes'])
    for root in (PRIOR,PARENT):
        for p in root.rglob('*'):
            if p.is_file() and 'confirmation' not in p.relative_to(root).parts and p.suffix!='.pyc':protected[str(p)]=r.file_sha256(p)
    for p,h in protected.items():assert r.file_sha256(p)==h,(p,'protected input changed')
    for name in ('train.csv','validation.csv','clock.json'):
        if name=='clock.json':
            clock=json.loads((PRIOR/name).read_text())
            assert min(clock['heavy_stop_epoch']-time.time(),clock['remaining_at_record']-1500-(time.monotonic()-clock['recorded_monotonic']))>6600
            r.dump(ROOT/name,clock)
        else:(ROOT/name).symlink_to(PRIOR/name)
    for role in r.inherited.PANELS:(ROOT/f'{role}_shared_keys.npz').symlink_to(PRIOR/f'{role}_shared_keys.npz')
    for category in ('trials','evaluations'):
        (ROOT/category).mkdir(exist_ok=False)
        for variant in ('control','attention','pool'):
            trial=f'{variant}_s42_e12';(ROOT/category/trial).symlink_to(PRIOR/category/trial,target_is_directory=True)
    r.dump(ROOT/'audit.json',dict(audit,protected_hashes=protected,continuation_started_epoch=time.time(),source_hashes=sources()))
    r.dump(ROOT/'execution_source_hashes.json',sources())
    print('Prepared continuation; protected',len(protected),'files; original invocation clock preserved',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','fit','measure'])
    parser.add_argument('--name',choices=['control','attention','pool']);parser.add_argument('--seed',type=int,choices=[73,101])
    parser.add_argument('--trial');parser.add_argument('--assessment',action='store_true');args=parser.parse_args();r.torch.set_num_threads(1)
    if args.stage=='prepare':prepare()
    elif args.stage=='fit':r.fit(args.name,args.seed,12)
    else:
        assert '_s42_' not in args.trial,'Never write through a reused evaluation link'
        r.measure(args.trial,('assessment',) if args.assessment else ('tune','select'))
