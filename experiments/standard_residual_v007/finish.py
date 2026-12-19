"""Low-frequency local wait, bounded final checks, then cleanup/handoff."""
import json
from pathlib import Path
import signal
import sys
import time

from supervise import run,ROOT
HERE=Path(__file__).resolve().parent


def main():
    clock=json.loads((ROOT/'clock.json').read_text())
    def remaining():
        return min(clock['deadline_epoch']-time.time(),clock['remaining_at_record']-(time.monotonic()-clock['recorded_monotonic']))
    while not (ROOT/'execution_complete.json').exists():
        if (ROOT/'execution_failed.json').exists() or remaining()<=1500:
            failure=(ROOT/'execution_failed.json').read_text() if (ROOT/'execution_failed.json').exists() else 'heavy cutoff reached'
            (HERE/'report.md').write_text('# v007 partial execution\n\nRetain inherited v006 control. No promotion.\n\nExecution did not complete; preserved failure/status/logs under results/standard_residual_v007.\n\n'+failure+'\n')
            raise RuntimeError('Scientific execution incomplete; see preserved failure/status')
        time.sleep(30)
    checks={}
    for name,argv,seconds in [
        ('verify',[sys.executable,'-u',str(HERE/'finalize.py'),'verify'],300),
        ('final_tests',[sys.executable,'-m','pytest','-q','tests','experiments/model_comparison_v005/test_model_comparison_v005.py',
                        'experiments/standard_methodology_v006/test_standard_methodology_v006.py',str(HERE/'test_standard_residual_v007.py')],360)]:
        checks[name]=run(name,argv,min(seconds,remaining()-120),heavy=False)
        if not checks[name]['complete']:
            (ROOT/'final_checks_failed.json').write_text(json.dumps(checks,indent=2))
            raise RuntimeError('Final check failed '+name)
    budget=min(300,remaining())
    if budget<=0:raise RuntimeError('Original deadline exhausted')
    def expired(signum,frame):raise TimeoutError('Bounded final summary expired')
    signal.signal(signal.SIGALRM,expired);signal.alarm(max(1,int(budget)))
    from finalize import summarize
    summarize()
    signal.alarm(0)
    (ROOT/'final_checks_complete.json').write_text(json.dumps(dict(checks=checks,completed_epoch=time.time()),indent=2))


if __name__=='__main__':main()
