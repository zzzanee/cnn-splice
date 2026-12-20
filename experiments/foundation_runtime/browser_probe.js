'use strict';
// Diagnostic scanner only: fixed existing 320nt graph, exhaustive both strands.
const profiles = ['balanced', 'recall70', 'recall80', 'recall90', 'recall95'];
function validate(sequence) {
  if (typeof sequence !== 'string' || !sequence.length || /[^ACGTRYMKBDHVNSW]/i.test(sequence)) throw Error('Unsupported or empty DNA');
  return sequence.toUpperCase();
}
function reverseComplement(text) {
  const table = {A:'T',C:'G',G:'C',T:'A',R:'Y',Y:'R',M:'K',K:'M',B:'V',V:'B',D:'H',H:'D',N:'N',S:'S',W:'W'};
  return [...text].reverse().map(c => table[c]).join('');
}
function selectedAnchors(text) {
  const prefix = new Int32Array(text.length + 1), ids = [];
  for (let j=0; j<text.length; j++) prefix[j+1] = prefix[j] + ("ACGT".includes(text[j]) ? 0 : 1);
  for (let j=160; j<=text.length-160; j++) if (prefix[j+160]===prefix[j-160]) ids.push(j);
  return ids;
}
function callsFor(rows, policy) {
  const calls=[];
  for (const p of profiles) for (let c=0; c<2; c++) {
    const label = ['donor','acceptor'][c], threshold = policy[p][label];
    if (threshold===null) continue;
    for (const r of rows) if (r.scores[c+1]>=threshold) calls.push([p,label,r.strand,r.position]);
  }
  return calls;
}
async function scan(session, sequence, policy, profile=false) {
  const stages={}, began=performance.now();
  function record(name,t) {if(profile) stages[name]=(stages[name]||0)+performance.now()-t;}
  let t=performance.now();sequence=validate(sequence);record('validation',t);
  const n=sequence.length, rows=[], coverage={requested_strand_positions:2*n,scored_strand_positions:0,sequence_end:0,ambiguous:0};
  for (const strand of ['+','-']) {
    t=performance.now();const text=strand==='+' ? sequence : reverseComplement(sequence);record('orientation',t);
    t=performance.now();const ids=selectedAnchors(text);record('eligibility',t);
    const endCount=n<320 ? n : 319;
    coverage.sequence_end+=endCount;
    coverage.scored_strand_positions+=ids.length;
    coverage.ambiguous+=n-endCount-ids.length;
    for (let at=0; at<ids.length; at+=128) {
      t=performance.now();const batch=ids.slice(at,at+128), data=new Float32Array(batch.length*4*320);
      for (let k=0; k<batch.length; k++) for (let j=0; j<320; j++) {
        const b='ACGT'.indexOf(text[batch[k]-160+j]);
        data[(k*4+b)*320+j]=1;
      }
      const input=new ort.Tensor('float32',data,[batch.length,4,320]);record('window_encoding_tensor',t);
      t=performance.now();const output=await session.run({windows:input}), logits=output.logits.data;record('session_run_upload_forward_download',t);
      t=performance.now();for (let k=0; k<batch.length; k++) {
        const a=[logits[k*3],logits[k*3+1],logits[k*3+2]], maximum=Math.max(...a), exp=a.map(v=>Math.exp(v-maximum)), sum=exp.reduce((a,b)=>a+b,0);
        const j=batch[k], position=strand==='+' ? j+1 : n-j;
        // Compute motifs as the native complete scanner does, even though exhaustive calls do not gate them.
        const donor=text.slice(j,j+2)==='GT', acceptor=text.slice(j-1,j+1)==='AG';
        rows.push({strand,position,scores:exp.map(v=>v/sum),donor,acceptor});
      }
      input.dispose(); output.logits.dispose();record('softmax_score_motif_assembly',t);
    }
  }
  t=performance.now();rows.sort((a,b)=>a.strand===b.strand ? a.position-b.position : (a.strand==='+' ? -1 : 1));record('sort',t);
  t=performance.now();const calls=callsFor(rows,policy);record('call_assembly_all_profiles',t);
  return {rows,coverage,calls,...(profile ? {stage_ms:stages,profiled_total_ms:performance.now()-began} : {})};
}
function assertEqual(a,b,name) { if (JSON.stringify(a)!==JSON.stringify(b)) throw Error('Parity failure: '+name); }
function assertFixture(actual, fixture) {
  assertEqual(actual.coverage,fixture.coverage,fixture.name+' coverage');
  assertEqual(actual.rows.map(r=>[r.strand,r.position]),fixture.identities,fixture.name+' coordinates');
  assertEqual(actual.calls,fixture.calls,fixture.name+' calls');
  let max=0;
  for (let i=0;i<actual.rows.length;i++) for (let c=0;c<3;c++) {
    const ref=fixture.scores[i][c], error=Math.abs(actual.rows[i].scores[c]-ref);
    if (error>2e-5+1e-4*Math.abs(ref)) throw Error('Score tolerance: '+fixture.name+' '+i+' '+c+' '+error);
    max=Math.max(max,error);
  }
  return max;
}
window.runStudy = async function(provider) {
  const result={provider_requested:provider,user_agent:navigator.userAgent,secure_context:isSecureContext,cross_origin_isolated:crossOriginIsolated,
    webgpu_api:!!navigator.gpu,status:'started',timings:[],fixtures:[],memory_note:'JS heap only, not total browser/GPU memory'};
  try {
    if (!['wasm','webgpu'].includes(provider)) throw Error('Unknown provider');
    ort.env.wasm.wasmPaths='/ort/';ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
    ort.env.logLevel='verbose';
    if (navigator.gpu) {
      const adapter=await navigator.gpu.requestAdapter();
      result.adapter_available=!!adapter;
      if (adapter) result.adapter={...Object.fromEntries(['vendor','architecture','device','description','isFallbackAdapter'].map(k=>[k,adapter.info[k]])),features:[...adapter.features]};
      if (provider==='webgpu' && !adapter) throw Error('No WebGPU adapter');
    } else if (provider==='webgpu') throw Error('navigator.gpu unavailable');
    const began=performance.now();
    const fixtureData=await (await fetch('/fixtures.json')).json();
    result.fixture_fetch_ms=performance.now()-began;
    const modelStart=performance.now(), model=await (await fetch('/model.onnx')).arrayBuffer();
    result.model_fetch_ms=performance.now()-modelStart;result.model_bytes=model.byteLength;
    const load=performance.now();
    const options={executionProviders:[provider],logSeverityLevel:0,logVerbosityLevel:1};
    if (provider==='webgpu') options.extra={session:{disable_cpu_ep_fallback:'1'}};
    result.cpu_ep_fallback_disabled=provider==='webgpu';
    const session=await ort.InferenceSession.create(model,options);
    result.session_create_ms=performance.now()-load;result.runtime_version=ort.env.versions;
    for (const bad of ['',null,'ACGTZ']) {let rejected=false;try{validate(bad);}catch{rejected=true;}if(!rejected)throw Error('Invalid input accepted');}
    for (const fixture of fixtureData.fixtures) {
      const t=performance.now(), actual=await scan(session,fixture.sequence,fixtureData.policy);
      result.fixtures.push({name:fixture.name,ms:performance.now()-t,max_score_abs_error:assertFixture(actual,fixture),calls:actual.calls.length,coverage:actual.coverage});
    }
    // Same exact 1/10kb sequences as native, supplied locally rather than a different PRNG.
    const sequences=await (await fetch('/timing_sequences.json')).json();
    for (const length of [1000,10000]) {
      const sequence=sequences[String(length)], t=performance.now();
      const first=await scan(session,sequence,fixtureData.policy),warmup=performance.now()-t,repetitions=[];
      assertEqual(first.coverage,sequences.coverage[String(length)],'timing coverage');
      assertEqual(first.calls,sequences.calls[String(length)],'timing calls');
      for (let repeat=0;repeat<3;repeat++) {const start=performance.now();await scan(session,sequence,fixtureData.policy);repetitions.push(performance.now()-start);}
      result.timings.push({length,first_complete_warmup_ms:warmup,repetitions_ms:repetitions,median_ms:[...repetitions].sort((a,b)=>a-b)[1],coverage:first.coverage,calls:first.calls.length});
    }
    const diagnostic=await scan(session,sequences['10000'],fixtureData.policy,true);
    assertEqual(diagnostic.calls,sequences.calls['10000'],'profile calls');
    result.profile10kb={stage_ms:diagnostic.stage_ms,profiled_total_ms:diagnostic.profiled_total_ms};
    result.memory=performance.memory ? {js_heap_limit:performance.memory.jsHeapSizeLimit,total_js_heap:performance.memory.totalJSHeapSize,used_js_heap:performance.memory.usedJSHeapSize} : null;
    await session.release();result.status='passed';
  } catch(error) {result.status='blocked_or_failed';result.error=String(error);result.stack=error.stack;}
  window.studyResult=result;return result;
};
