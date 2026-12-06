import json, random, subprocess, time, urllib.request, statistics, sys, os, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
model=r'H:\HuggingFace\hub\models--ggml-org--vllm-d3-mini-GGUF\snapshots\8b29fd3b87373ea85fa59cc2f26251c1591d771a\vllm-d3-mini-Q4_K_M.gguf'
exe=r'H:\VizIdeas-tools\llama-b12894\llama-server.exe'
rows=[json.loads(line) for line in (root/'data/llmzszl-test.jsonl').read_text(encoding='utf8').splitlines()]
kind=sys.argv[1];model=sys.argv[2];indexes=list(range(3 if os.environ.get('SCHOOLBENCH_SMOKE') else len(rows)))
probe=os.environ.get('SCHOOLBENCH_PROBE_INDEX')
if probe:indexes=[int(probe)]
outdir=root/'results'/(kind+('-probe-'+probe if probe else '-smoke' if os.environ.get('SCHOOLBENCH_SMOKE') else '-full'));outdir.mkdir(exist_ok=True)
output=outdir/'answers.jsonl';done={json.loads(x)['index']:json.loads(x) for x in output.read_text(encoding='utf8').splitlines()} if output.exists() else {}
meta={'model':model,'dataset_sha256':hashlib.sha256((root/'data/llmzszl-test.jsonl').read_bytes()).hexdigest(),'runtime':'llama-b12894 /v1/systemone'}
m=outdir/'metadata.json'
if m.exists() and json.loads(m.read_text(encoding='utf8'))!=meta:raise ValueError('Resume metadata differs')
m.write_text(json.dumps(meta,indent=2),encoding='utf8')
if set(done)==set(indexes):
 print(kind,'already complete; skipped',flush=True);sys.exit(0)
base='http://127.0.0.1:18084'
def request(path,body=None):
 data=json.dumps(body,ensure_ascii=False).encode() if body else None
 with urllib.request.urlopen(urllib.request.Request(base+path,data,{'Content-Type':'application/json'}),timeout=120) as r:return json.load(r)
def ask(row):
 return request('/v1/systemone',{'state':row['question'],'questions':{'exam':{'type':'choice','instructions':'Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a.','criteria':{chr(65+i):v for i,v in enumerate(row['answers'])}}}})
with (outdir/'runtime-events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps({'batch_size':2048,'ubatch_size':2048,'saved_answers':len(done),'probe':probe})+'\n')
with (outdir/'server.log').open('a',encoding='utf8') as log:
 p=subprocess.Popen([exe,'--model',model,'--port','18084','--ctx-size','4096','--batch-size','2048','--ubatch-size','2048','--n-gpu-layers','99','--parallel','1'],stdout=log,stderr=subprocess.STDOUT)
 try:
  for i in range(120):
   if p.poll() is not None:raise RuntimeError('server exited: see log')
   try:
    if request('/health').get('status')=='ok':break
   except OSError:time.sleep(1)
  else:raise TimeoutError('server startup')
  ask(rows[indexes[0]]);out=[]
  for i in indexes:
   if i in done:continue
   t=time.perf_counter();reply=ask(rows[i]);elapsed=time.perf_counter()-t
   ans=reply['answers']['exam']['choice'];expected=chr(65+rows[i]['correct_answer_index']);item={'index':i,'answer':ans,'expected':expected,'correct':ans==expected,'seconds':elapsed,'status':'valid' if ans in [chr(65+j) for j in range(len(rows[i]['answers']))] else 'invalid'};out.append(item);done[i]=item
   with output.open('a',encoding='utf8') as f:f.write(json.dumps(item)+'\n')
   if (len(done)<=100 and len(done)%10==0) or len(done)%100==0 or len(done)==len(indexes):print(kind,len(done),'/',len(indexes),flush=True)
  print(kind,'completed',len(done),flush=True)
 finally:
  p.terminate()
  try:p.wait(timeout=15)
  except subprocess.TimeoutExpired:p.kill();p.wait()
