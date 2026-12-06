import json, random, re, statistics, subprocess, time, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/llmzszl-test.jsonl'
BASE=Path(r'H:\VizIdeas-tools\llama-b12894\llama-server.exe')
MODELS=[
 ('qwen35-4b-q4','H:\\HuggingFace\\hub\\models--ggml-org--Qwen3.5-4B-GGUF\\snapshots\\8d43d974efc48399cb58957ad49c8b26bf5a109c\\Qwen3.5-4B-Q4_K_M.gguf','fast'),
 ('ministral3-8b-instruct-q4','H:\\HuggingFace\\hub\\models--mistralai--Ministral-3-8B-Instruct-2512-GGUF\\snapshots\\0102285ad796bd99af90f58de616092e5630e970\\Ministral-3-8B-Instruct-2512-Q4_K_M.gguf','fast'),
 ('ministral3-3b-reasoning-q4','H:\\HuggingFace\\hub\\models--mistralai--Ministral-3-3B-Reasoning-2512-GGUF\\snapshots\\b432f0a2c144af8a1937b06e2ea7f75ebb4d0b31\\Ministral-3-3B-Reasoning-2512-Q4_K_M.gguf','reason')]
rows=[json.loads(s) for s in DATA.open(encoding='utf-8')]
indices=random.Random(42).sample(range(len(rows)),30)
def req(path,payload=None,timeout=300):
 data=None if payload is None else json.dumps(payload,ensure_ascii=False).encode()
 r=urllib.request.Request('http://127.0.0.1:18090'+path,data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(r,timeout=timeout) as x:return json.load(x)
def prompt(row,reason):
 opts='\n'.join(f'{chr(65+i)}. {a}' for i,a in enumerate(row['answers']))
 instruction=('Rozwiąż zadanie. Możesz krótko rozumować. Na końcu podaj dokładnie ANSWER: X, gdzie X to litera odpowiedzi.' if reason else 'Wybierz jedną poprawną odpowiedź. Odpowiedz wyłącznie literą, bez wyjaśnienia.')
 return f'{instruction}\n\n{row["question"]}\n{opts}'
def parse(text, reason):
 if reason:
  found=re.findall(r'ANSWER\s*:\s*([A-F])\b',text,re.I)
  if found:return found[-1].upper()
  trailing=re.search(r'(?:^|\n)\s*([A-F])\s*$',text)
  if trailing:return trailing.group(1).upper()
 found=re.match(r'\s*([A-F])\b',text)
 return found.group(1).upper() if found else None
outdir=ROOT/'results'/'new-small-models-pilot-n30-seed42';outdir.mkdir(exist_ok=True)
for name,model,mode in MODELS:
 port=18090
 cmd=[str(BASE),'--model',model,'--port',str(port),'--ctx-size','4096','--n-gpu-layers','99','--jinja']
 proc=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 try:
  for _ in range(240):
   if proc.poll() is not None: raise RuntimeError(f'{name}: llama-server exited {proc.returncode}')
   try:req('/health',timeout=2);break
   except Exception:time.sleep(1)
  else:raise TimeoutError(f'{name}: server startup timed out')
  cap=512 if mode=='reason' else 16
  def infer(row):
   payload={'model':'local','messages':[{'role':'user','content':prompt(row,mode=='reason')}], 'temperature':0,'max_tokens':cap}
   if mode=='fast':payload['chat_template_kwargs']={'enable_thinking':False}
   response=req('/v1/chat/completions',payload,timeout=600)
   return response['choices'][0]['message']['content']
  infer(rows[indices[0]])
  results=[]
  for pos,index in enumerate(indices,1):
   row=rows[index];start=time.perf_counter();answer=infer(row);elapsed=time.perf_counter()-start
   choice=parse(answer,mode=='reason');expected=chr(65+row['correct_answer_index'])
   result={'index':index,'answer':choice,'expected':expected,'correct':choice==expected,'seconds':round(elapsed,4),'type':row['type'],'subject':row['name'],'completion_chars':len(answer)}
   results.append(result);print(f'{name} {pos}/30 {elapsed:.2f}s answer={choice} correct={result["correct"]}',flush=True)
  summary={'model':name,'file':model,'quantization':'Q4_K_M','seed':42,'sample_size':30,'warmup':1,'gpu_layers':99,'mode':mode,'max_tokens':cap,'correct':sum(x['correct'] for x in results),'median_seconds':statistics.median(x['seconds'] for x in results),'mean_seconds':statistics.mean(x['seconds'] for x in results),'results':results}
  (outdir/f'{name}.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
  print('SUMMARY '+json.dumps({k:summary[k] for k in ('model','correct','median_seconds','mean_seconds','mode','max_tokens')},ensure_ascii=False),flush=True)
 finally:
  proc.terminate()
  try:proc.wait(timeout=15)
  except subprocess.TimeoutExpired:proc.kill();proc.wait()

