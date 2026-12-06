"""Resumable two-way benchmark for the December model releases.

Run with the isolated basal-engine 3.0.3 Python environment on H:.
Technical failures stop a run; they are never counted as wrong answers.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/llmzszl-test.jsonl'
PROFILES={
 'basal3-mini-int8':('Remek/basal-3.0-mini','a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d','native-int8'),
 'omni2-nano-bf16':('Remek/basal-omni-2.0-nano','2702c64c4528d3dbe925e1aa5a6c38d80f245a0a','reference-bf16'),
 'basal3-mini-bf16':('Remek/basal-3.0-mini','a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d','reference-bf16'),
 'omni2-mini-bf16':('Remek/basal-omni-2.0-mini','b2c623e05d1ffa6f6d21d8dd0b2fd03df5a0ef60','reference-bf16'),
 'basal3-max-bf16':('Remek/basal-3.0-max','edf6d178727b34e95699da7247d052ab002f5646','reference-bf16'),
 'omni2-max-bf16':('Remek/basal-omni-2.0-max','2ced01c2e254c70a8c4837d3758181a572232fad','reference-bf16'),
}
INSTRUCTION='Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a.'
BASE='http://127.0.0.1:18082'

def http(path,body=None,timeout=300):
 data=None if body is None else json.dumps(body,ensure_ascii=False).encode('utf-8')
 req=urllib.request.Request(BASE+path,data,{'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('profile',choices=PROFILES)
 p.add_argument('--sample',type=int,default=30,help='Random sample, or 0 for all 18821 questions')
 p.add_argument('--seed',type=int,default=42)
 p.add_argument('--gpu-gib',type=int,default=5)
 p.add_argument('--output',type=Path)
 a=p.parse_args()
 if a.sample<0:p.error('sample must be non-negative')
 rows=[json.loads(line) for line in DATA.open(encoding='utf-8')]
 if a.sample>len(rows):p.error('sample exceeds dataset')
 indexes=sorted(random.Random(a.seed).sample(range(len(rows)),a.sample)) if a.sample else list(range(len(rows)))
 repo,rev,kind=PROFILES[a.profile]
 model=Path('H:/HuggingFace/hub')/('models--'+repo.replace('/','--'))/'snapshots'/rev
 if not model.is_dir():raise FileNotFoundError(f'Model not downloaded: {model}')
 out=a.output or ROOT/'results'/f"night-v3-{a.profile}-{'full' if not a.sample else f'n{a.sample}-seed{a.seed}'}"
 out.mkdir(parents=True,exist_ok=True)
 versions={k:importlib.metadata.version(k) for k in ['basal-engine','torch','transformers','accelerate']}
 meta={'profile':a.profile,'model':repo,'revision':rev,'runtime':kind,'reading':'two-way','versions':versions,
       'dataset_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'sample':a.sample,'seed':a.seed,
       'order':'dataset order' if not a.sample else 'sorted random sample','orders':1,'calibration':False,
       'instruction':INSTRUCTION,'option_keys':'hide','gpu_budget_gib':a.gpu_gib if kind=='reference-bf16' else None,
       'note':'Reference BF16 backend is distinct from vendor runtime; GPU/RAM storage is not a GPU/CPU compute fraction.',
       'reference_source_sha256':hashlib.sha256((ROOT/'scripts/bidirectional_reference.py').read_bytes()).hexdigest() if kind=='reference-bf16' else None,
       'native_graph_profile':{'tokens':[128,256,512,1024,2048],'reads':[8],'memory_gib':0.5} if kind=='native-int8' else None}
 m=out/'metadata.json'
 if m.exists() and json.loads(m.read_text(encoding='utf-8'))!=meta:raise ValueError('Metadata mismatch: use a different output directory')
 m.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
 result=out/'answers.jsonl';done={}
 if result.exists():
  for number,line in enumerate(result.read_text(encoding='utf-8').splitlines(),1):
   r=json.loads(line)
   if r['index'] in done:raise ValueError(f'Duplicate result index at line {number}')
   done[r['index']]=r
 if not set(done).issubset(indexes):raise ValueError('Saved indexes differ from the selected sample')
 print(f'{a.profile}: saved {len(done)}/{len(indexes)}',flush=True)
 if len(done)==len(indexes):return
 server=None;log=None;backend=None
 try:
  if kind=='reference-bf16':
   from bidirectional_reference import BidirectionalReference
   backend=BidirectionalReference(model,rows[indexes[0]],gpu_gib=a.gpu_gib)
   (out/'placement.json').write_text(json.dumps({'device_map':backend.placement,'storage':backend.storage},indent=2),encoding='utf-8')
   def ask(row):return backend.ask(row)
  else:
   import socket
   with socket.socket() as sock:sock.bind(('127.0.0.1',18082))
   env=os.environ.copy();env['HF_HOME']='H:/HuggingFace'
   env['TRITON_CACHE_DIR']='H:/VizIdeas-tools/basal-3.0.3-cache/triton'
   env['TORCHINDUCTOR_CACHE_DIR']='H:/VizIdeas-tools/basal-3.0.3-cache/inductor'
   env['CC']=str(Path(sys.prefix)/'Lib/site-packages/triton/runtime/tcc/tcc.exe')
   env['PYTHONUTF8']='1'
   log=(out/'server.log').open('w',encoding='utf-8')
   cmd=[sys.executable,'-u',str(ROOT/'scripts/basal3_pilot_server.py'),'--model',str(model),'--mode','int8',
       '--llama-graph','on','--quant-load','cpu','--template-prefix','off','--orders','1','--no-calibration',
       '--graph-memory-gb','0.5','--port','18082']
   server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
   for attempt in range(600):
    if server.poll() is not None:raise RuntimeError('Native server failed; see server.log')
    try:
     if http('/health',timeout=2).get('status')=='ok':break
    except (OSError,ValueError):pass
    if attempt%20==0:print(f'{a.profile}: starting GPU server ({attempt}s)...',flush=True)
    time.sleep(1)
   else:raise TimeoutError('Native server did not start in 10 minutes')
   (out/'capabilities.json').write_text(json.dumps(http('/v1/capabilities'),indent=2),encoding='utf-8')
   def ask(row):
    payload={'state':row['question'],'questions':{'exam':{'type':'choice','instructions':INSTRUCTION,'option_keys':'hide',
             'criteria':{chr(65+i):v for i,v in enumerate(row['answers'])}}}}
    d=http('/v1/systemone',payload)
    return {'answer':d['answers']['exam']['choice'],'prompt_tokens':d.get('usage',{}).get('longest_prompt_tokens')}
  print(f'{a.profile}: warming up...',flush=True)
  ask(rows[indexes[0]])
  with result.open('a',encoding='utf-8',buffering=1) as f:
   for index in indexes:
    if index in done:continue
    start=time.perf_counter();reply=ask(rows[index]);elapsed=time.perf_counter()-start
    answer=reply['answer'];expected=chr(65+rows[index]['correct_answer_index'])
    if answer not in [chr(65+i) for i in range(len(rows[index]['answers']))]:raise ValueError('Invalid decision')
    item={'index':index,'answer':answer,'expected':expected,'correct':answer==expected,'seconds':round(elapsed,6),
          'status':'valid','prompt_tokens':reply.get('prompt_tokens')}
    f.write(json.dumps(item,ensure_ascii=False)+'\n');done[index]=item
    n=len(done)
    if (n<=100 and n%10==0) or n%100==0 or n==len(indexes):
     mean=statistics.mean(r['seconds'] for r in done.values());remaining=(len(indexes)-n)*mean/3600
     print(f"{a.profile}: {n}/{len(indexes)} | correct {sum(r['correct'] for r in done.values())} | {mean:.3f}s/q | remaining ~{remaining:.1f}h",flush=True)
  secs=[r['seconds'] for r in done.values()]
  summary={'n':len(done),'correct':sum(r['correct'] for r in done.values()),'mean_seconds':statistics.mean(secs),
           'median_seconds':statistics.median(secs),'total_seconds':sum(secs),'projected_full_hours':statistics.mean(secs)*len(rows)/3600}
  (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
  print('SUMMARY',json.dumps(summary),flush=True)
 finally:
  if server:
   server.terminate()
   try:server.wait(timeout=20)
   except subprocess.TimeoutExpired:server.kill();server.wait()
  if log:log.close()

if __name__=='__main__':main()
