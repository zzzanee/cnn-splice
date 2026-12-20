"""Verify deployment evidence independently of timing/execution entrypoints."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics

BASE=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ROOT=BASE/'results/foundation_runtime'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parent=BASE/'experiments/foundation_data'
    completion=json.loads((parent/'completion.json').read_text())
    assert completion['completed'] and completion['within_deadline']
    for p,h in completion['output_sha256'].items():assert sha(BASE/p)==h,p
    recipe=json.loads((parent/'recipe.json').read_text())
    incumbent=recipe['incumbent']
    for p,h in [(Path(incumbent['artifact'])/'model.ts',incumbent['model_sha256']),(incumbent['policy_path'],incumbent['policy_sha256'])]:assert sha(p)==h,p
    native=json.loads((HERE/'native_results.json').read_text())
    for r in native['rows']:
        assert len(r['warm_repetitions_seconds'])==3
        assert r['median_seconds']==statistics.median(r['warm_repetitions_seconds'])
        c=r['coverage'];assert sum(c[k] for k in ('scored_strand_positions','sequence_end','ambiguous'))==c['requested_strand_positions']==2*r['length']
        assert r['exact_cpu_call_identity'] and r['cpu_score_max_abs_error']<=2e-5
    export=json.loads((HERE/'export_results.json').read_text())
    assert export['passed'] and export['exact_calls_coordinates_masks']
    assert sha(BASE/export['model_path'])==export['model_sha256']
    assert (BASE/export['model_path']).stat().st_size==export['bytes']
    evidence={}
    for provider,run in [('wasm','browser_wasm_profile'),('webgpu','browser_webgpu_profile')]:
        r=json.loads((HERE/f'browser_{provider}_results.json').read_text())
        assert r['status']=='passed' and r['local_only'] and r['secure_context']
        assert len(r['fixtures'])==7 and all(f['max_score_abs_error']<=2e-5 for f in r['fixtures'])
        for f in r['fixtures']:
            c=f['coverage'];assert sum(c[k] for k in ('scored_strand_positions','sequence_end','ambiguous'))==c['requested_strand_positions']
        for t in r['timings']:
            assert len(t['repetitions_ms'])==3 and t['median_ms']==statistics.median(t['repetitions_ms'])
        actual='WebGpuExecutionProvider' if provider=='webgpu' else 'CPUExecutionProvider'
        log=ROOT/run/'console.log'
        assert re.search(r'All nodes placed on \['+actual+r'\]',log.read_text()),actual
        if provider=='webgpu':assert r['cpu_ep_fallback_disabled'] and r['adapter']['isFallbackAdapter'] is False
        total=0;gz=0;assets={}
        for url in dict.fromkeys(x['url'] for x in r['served_assets'] if x['url'].startswith('/ort/')):
            p=ROOT/'browser_deps/node_modules/onnxruntime-web/dist'/Path(url).name
            total+=p.stat().st_size;gz+=len(gzip.compress(p.read_bytes(),mtime=0));assets[str(p.relative_to(BASE))]=sha(p)
        evidence[provider]=dict(actual_provider=actual,provider_log_sha256=sha(log),provider_log_path=str(log.relative_to(BASE)),runtime_raw_bytes=total,runtime_gzip_bytes=gz,
            score_tolerance_passed=True,exact_fixture_calls_coordinates_masks=True,runtime_assets_sha256=assets)
    deps={}
    for p in (ROOT/'python_deps').glob('*.dist-info/METADATA'):
        lines=p.read_text().splitlines();name=next(v[6:]for v in lines if v.startswith('Name: '));version=next(v[9:]for v in lines if v.startswith('Version: '));deps[name]=version
    dump=dict(passed=True,parent_outputs_unchanged=True,incumbent_unchanged=True,export_sha256=export['model_sha256'],providers=evidence,
        isolated_python_dependencies=deps,npm_lock_sha256=sha(ROOT/'browser_deps/package-lock.json'),
        source_sha256={str(p.relative_to(BASE)):sha(p)for p in HERE.iterdir()if p.is_file() and p.suffix in ('.py','.mjs','.js','.html')},
        limitations=['One synthetic sequence per timing length, three repetitions','Headless Chrome159 on Apple M3 only','No biological validation or mobile/Safari/Firefox measurement','Memory is framework/process/JS-heap evidence, not isolated GPU peak'])
    (HERE/'verification.json').write_text(json.dumps(dump,indent=2)+'\n')
    print('F04 evidence identities, coverage, medians and actual execution providers verified')


if __name__=='__main__':main()
