import json, random, time, subprocess, statistics
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
import bielik_one_run as b
rows=[json.loads(s) for s in b.DATA.open(encoding='utf-8')]
log=Path('results/bielik-one-validation.log').open('w',encoding='utf-8')
s=subprocess.Popen([str(b.SERVER),'--model',str(b.MODEL),'--host','127.0.0.1','--port','18081','--ctx-size','4096','--n-gpu-layers','99','--jinja','--parallel','1'],stdout=log,stderr=subprocess.STDOUT)
try:
 for i in range(120):
  if s.poll() is not None: raise RuntimeError('server died')
  try:
   if b.request('/health',timeout=2).get('status')=='ok': break
  except Exception: time.sleep(1)
 else: raise RuntimeError('not ready')
 template=ImmutableSandboxedEnvironment().from_string(Path('results/bielik-one-chat_template.jinja').read_text(encoding='utf-8'))
 for messages in [[{'role':'system','content':b.SYSTEM},{'role':'user','content':'Zażółć gęślą jaźń\nA. A: test'}], [{'role':'system','content':b.SYSTEM},{'role':'user','content':'Stan\n\nRead the input again:\nStan'}]]:
  original=template.render(messages=messages,add_generation_prompt=True)
  local=b.request('/apply-template',{'messages':messages})['prompt']
  print('template_equal',original==local,'original_end',repr(original[-40:]),'local_end',repr(local[-40:]),flush=True)
  if original!=local: raise ValueError('Different chat template')
 longest=sorted(range(len(rows)), key=lambda i:len(rows[i]['question'])+sum(map(len,rows[i]['answers'])),reverse=True)[:50]
 max_tokens=0
 for i in longest:
  row=rows[i];opts='\n'.join(f'{chr(65+j)}. {chr(65+j)}: {v}' for j,v in enumerate(row['answers']))
  c=f"State:\n{row['question']}\n\nQuestion: {b.INSTRUCTION}\n\nOptions:\n{opts}"
  user=c+'\n\nRead the input again:\n'+c+'\n\nAnswer with the letter of the correct option.'
  p=b.request('/apply-template',{'messages':[{'role':'system','content':b.SYSTEM},{'role':'user','content':user}]})['prompt']
  t=b.request('/tokenize',{'content':p,'parse_special':True,'add_special':True})['tokens']
  max_tokens=max(max_tokens,len(t))
 print('50 longest char prompts max tokens',max_tokens,flush=True)
 idx=sorted(random.Random(2026).sample(range(len(rows)),100));b.ask(rows[idx[0]]); results=[]
 for i in idx:
  start=time.perf_counter();a,t=b.ask(rows[i]);results.append({'index':i,'answer':a,'expected':chr(65+rows[i]['correct_answer_index']),'seconds':time.perf_counter()-start})
  if len(results)%25==0:print('validation',len(results),flush=True)
 summary={'n':len(results),'correct':sum(x['answer']==x['expected'] for x in results),'mean_seconds':statistics.mean(x['seconds'] for x in results),'estimated_hours':statistics.mean(x['seconds'] for x in results)*len(rows)/3600,'longest_50_max_tokens':max_tokens,'results':results}
 Path('results/bielik-one-validation-n100.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print('summary',json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)
finally:
 s.terminate()
 try:s.wait(timeout=15)
 except subprocess.TimeoutExpired:s.kill();s.wait()
 log.close()
