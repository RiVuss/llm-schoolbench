import json, random, subprocess, time, urllib.request, statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1]
model=r'H:\HuggingFace\hub\models--russian-oracle--laya-multilingual-GGUF\snapshots\a4d5c812458a214db8af75e416505200a38f8306\laya-multilingual-Q8_0.gguf'
exe=r'H:\VizIdeas-tools\llama-b12894\llama-server.exe'
rows=[json.loads(line) for line in (root/'data/llmzszl-test.jsonl').read_text(encoding='utf8').splitlines()]
indexes=sorted(random.Random(42).sample(range(len(rows)),10))
base='http://127.0.0.1:18084'
def request(path,body=None):
 data=json.dumps(body,ensure_ascii=False).encode() if body else None
 with urllib.request.urlopen(urllib.request.Request(base+path,data,{'Content-Type':'application/json'}),timeout=120) as r:return json.load(r)
def ask(row):
 return request('/v1/systemone',{'state':row['question'],'questions':{'exam':{'type':'choice','instructions':'Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a.','criteria':{chr(65+i):v for i,v in enumerate(row['answers'])}}}})
with (root/'results/laya-q8-pilot-server.log').open('w',encoding='utf8') as log:
 p=subprocess.Popen([exe,'--model',model,'--port','18084','--ctx-size','4096','--n-gpu-layers','99','--parallel','1'],stdout=log,stderr=subprocess.STDOUT)
 try:
  for i in range(120):
   if p.poll() is not None:raise RuntimeError('server exited: see log')
   try:
    if request('/health').get('status')=='ok':break
   except OSError:time.sleep(1)
  else:raise TimeoutError('server startup')
  print('warmup',ask(rows[indexes[0]]),flush=True);out=[]
  for i in indexes:
   t=time.perf_counter();reply=ask(rows[i]);elapsed=time.perf_counter()-t
   ans=reply['answers']['exam']['choice'];expected=chr(65+rows[i]['correct_answer_index']);out.append({'index':i,'answer':ans,'expected':expected,'seconds':elapsed,'reply':reply});print(i,ans,expected,round(elapsed,3),flush=True)
  (root/'results/laya-q8-pilot.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
  print('mean',statistics.mean(x['seconds'] for x in out),'hours',statistics.mean(x['seconds'] for x in out)*18821/3600,flush=True)
 finally:
  p.terminate()
  try:p.wait(timeout=15)
  except subprocess.TimeoutExpired:p.kill();p.wait()

