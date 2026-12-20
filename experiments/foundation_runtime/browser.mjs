// Loopback-only diagnostic runner using installed Chrome and Node's built-in CDP WebSocket.
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url)), base=path.resolve(here,'../..'), root=path.join(base,'results/foundation_runtime');
const provider=process.argv[2] || 'wasm';
if (!['wasm','webgpu'].includes(provider)) throw Error('Use wasm or webgpu');
const run=path.join(root,'browser_'+provider+(process.argv[3] ? '_'+process.argv[3] : ''));
fs.mkdirSync(run); // Immutable attempt directory; do not reuse an old browser profile.
const ort=path.join(root,'browser_deps/node_modules/onnxruntime-web/dist');
const files={'/':path.join(here,'browser_probe.html'),'/probe.js':path.join(here,'browser_probe.js'),
  '/fixtures.json':path.join(root,'browser_fixtures.json'),'/timing_sequences.json':path.join(root,'timing_sequences.json'),'/model.onnx':path.join(root,'v006_mined32_s42.onnx')};
const served=[];
const server=http.createServer((req,res)=>{
  const url=new URL(req.url,'http://localhost');
  let file=files[url.pathname];
  if (url.pathname.startsWith('/ort/') && /^\/ort\/[A-Za-z0-9._-]+$/.test(url.pathname)) file=path.join(ort,path.basename(url.pathname));
  if (!file || !fs.existsSync(file)) {res.writeHead(404);res.end();return;}
  served.push({url:url.pathname,bytes:fs.statSync(file).size});
  const ext=path.extname(file),types={'.js':'application/javascript','.mjs':'application/javascript','.wasm':'application/wasm','.json':'application/json','.html':'text/html'};
  res.writeHead(200,{'Content-Type':types[ext] || 'application/octet-stream','Cross-Origin-Opener-Policy':'same-origin',
    'Cross-Origin-Embedder-Policy':'require-corp','Cache-Control':'no-store','Content-Security-Policy':"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; connect-src 'self'; object-src 'none'"});
  fs.createReadStream(file).pipe(res);
});
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
const port=server.address().port, chromeLog=fs.openSync(path.join(run,'chrome.log'),'w');
const chrome='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const child=spawn(chrome,['--headless=new','--remote-debugging-port=0','--remote-allow-origins=http://localhost',
  '--user-data-dir='+path.join(run,'profile'),'--no-first-run','--no-default-browser-check','--disable-background-networking',
  '--disable-component-update','--disable-sync','--metrics-recording-only','--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1',
  'about:blank'],{stdio:['ignore',chromeLog,chromeLog]});
let socket, nextId=1;const pending=new Map(), consoleLines=[];
const pause=ms=>new Promise(r=>setTimeout(r,ms));
function command(method,params={},sessionId) {
  const id=nextId++;
  return new Promise((resolve,reject)=>{pending.set(id,{resolve,reject});socket.send(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})}));});
}
let success=false;
try {
  const active=path.join(run,'profile/DevToolsActivePort');
  for(let n=0;!fs.existsSync(active);n++){if(n>100 || child.exitCode!==null)throw Error('Chrome debugging startup failed');await pause(100);}
  const [debugPort,wsPath]=fs.readFileSync(active,'utf8').trim().split('\n');
  socket=new WebSocket('ws://127.0.0.1:'+debugPort+wsPath);
  await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
  socket.addEventListener('message',event=>{
    const m=JSON.parse(event.data);
    if(m.id){const p=pending.get(m.id);if(p){pending.delete(m.id);m.error?p.reject(Error(JSON.stringify(m.error))):p.resolve(m.result);}}
    if(m.method==='Runtime.consoleAPICalled')consoleLines.push(m.params.args.map(a=>a.value ?? a.description ?? a.type).join(' '));
    if(m.method==='Runtime.exceptionThrown')consoleLines.push('EXCEPTION '+JSON.stringify(m.params));
    if(m.method==='Log.entryAdded' || m.method==='Network.loadingFailed')consoleLines.push(m.method+' '+JSON.stringify(m.params));
  });
  const hardware=await command('SystemInfo.getInfo');
  fs.writeFileSync(path.join(run,'system_info.json'),JSON.stringify(hardware,null,2)+'\n');
  const {targetId}=await command('Target.createTarget',{url:'about:blank'});
  const {sessionId}=await command('Target.attachToTarget',{targetId,flatten:true});
  await command('Runtime.enable',{},sessionId);await command('Page.enable',{},sessionId);
  await command('Log.enable',{},sessionId);await command('Network.enable',{},sessionId);
  consoleLines.push('NAVIGATION '+JSON.stringify(await command('Page.navigate',{url:'http://127.0.0.1:'+port+'/'},sessionId)));
  for(let n=0;;n++){
    const r=await command('Runtime.evaluate',{expression:'typeof window.runStudy === "function"',returnByValue:true},sessionId);
    if(r.result.value)break;
    if(n>200){consoleLines.push('PAGE '+JSON.stringify(await command('Runtime.evaluate',{expression:'JSON.stringify({url:location.href,ready:document.readyState,html:document.documentElement.outerHTML,ort:typeof ort})',returnByValue:true},sessionId)));throw Error('Local probe script did not load');}await pause(100);
  }
  const began=Date.now();
  const response=await command('Runtime.evaluate',{expression:`window.runStudy(${JSON.stringify(provider)})`,awaitPromise:true,returnByValue:true},sessionId);
  if(response.exceptionDetails)throw Error(JSON.stringify(response.exceptionDetails));
  const result=response.result.value;
  result.runner_elapsed_seconds=(Date.now()-began)/1000;result.chrome_pid=child.pid;result.local_only=true;result.external_name_resolution_blocked=true;
  result.served_assets=served;
  fs.writeFileSync(path.join(here,'browser_'+provider+'_results.json'),JSON.stringify(result,null,2)+'\n');
  console.log(JSON.stringify({status:result.status,provider,adapter:result.adapter,error:result.error,timings:result.timings}));
  success=result.status==='passed';
} finally {
  fs.writeFileSync(path.join(run,'console.log'),consoleLines.join('\n')+'\n');
  fs.writeFileSync(path.join(run,'served_assets.json'),JSON.stringify(served,null,2)+'\n');
  if(socket?.readyState===WebSocket.OPEN){try{await command('Browser.close');}catch{}socket.close();}
  child.kill('SIGTERM');await pause(500);
  server.closeAllConnections();await new Promise(resolve=>server.close(resolve));fs.closeSync(chromeLog);
}
process.exit(success?0:1);
