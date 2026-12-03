import json, random, time, urllib.request, statistics
from pathlib import Path
U='http://127.0.0.1:18081'
def post(path,data):
 req=urllib.request.Request(U+path,json.dumps(data,ensure_ascii=False).encode(),{'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=240) as r: return json.load(r)
rows=[json.loads(s) for s in Path('data/llmzszl-test.jsonl').open(encoding='utf-8')]
idx=sorted(random.Random(42).sample(range(len(rows)),30))
system='You are a decision model. Read the state and the question, then answer with the letter of the single best option. Use only the information in the state.'
def ask(row):
 options='\n'.join(f'{chr(65+i)}. {chr(65+i)}: {x}' for i,x in enumerate(row['answers']))
 content=f"State:\n{row['question']}\n\nQuestion: Wybierz jedną poprawną odpowiedź.\n\nOptions:\n{options}"
 user=content+'\n\nRead the input again:\n'+content+'\n\nAnswer with the letter of the correct option.'
 prompt=post('/apply-template',{'messages':[{'role':'system','content':system},{'role':'user','content':user}]})['prompt']
 result=post('/completion',{'prompt':prompt,'n_predict':1,'temperature':0,'top_k':0,'top_p':1,'min_p':0,'repeat_penalty':1,'logit_bias':[[i,100] for i in range(248320,248324)],'return_tokens':True,'cache_prompt':False})
 return result['tokens'][0],result.get('timings',{})
ask(rows[idx[0]])
out=[]
for i in idx:
 start=time.perf_counter(); token,timing=ask(rows[i]); seconds=time.perf_counter()-start
 out.append({'index':i,'token':token,'answer':chr(65+token-248320) if 248320<=token<248324 else None,'expected':chr(65+rows[i]['correct_answer_index']),'seconds':seconds,'timing':timing})
 if len(out)%10==0: print('done',len(out),'mean',round(statistics.mean(x['seconds'] for x in out),3),flush=True)
path=Path('results/bielik-one-pilot-n30-seed42.json'); path.parent.mkdir(exist_ok=True); path.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print('RESULT',json.dumps({'n':len(out),'mean':statistics.mean(x['seconds'] for x in out),'median':statistics.median(x['seconds'] for x in out),'correct':sum(x['answer']==x['expected'] for x in out),'invalid':sum(x['answer'] is None for x in out),'projected_hours':statistics.mean(x['seconds'] for x in out)*18821/3600}),flush=True)
