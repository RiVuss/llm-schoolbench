import json, random, time, statistics, sys
from pathlib import Path
import laya
root=Path(__file__).resolve().parents[1]
rows=[json.loads(line) for line in (root/'data/llmzszl-test.jsonl').read_text(encoding='utf8').splitlines()]
indexes=sorted(random.Random(42).sample(range(len(rows)),10))
start=time.perf_counter(); agent=laya.load('convaiinnovations/laya-multilingual',device='cuda',vegaml=False); print('Loaded',round(time.perf_counter()-start,1),flush=True)
def ask(row):
 return agent.predict(row['question'],{'exam':{'type':'choice','instructions':'Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a.','criteria':{chr(65+i):v for i,v in enumerate(row['answers'])}}},max_len=8192)
print('warmup',ask(rows[indexes[0]]),flush=True)
results=[]
for i in indexes:
 start=time.perf_counter();result=ask(rows[i]);elapsed=time.perf_counter()-start
 answer=result['answers']['exam']['choice'];expected=chr(65+rows[i]['correct_answer_index']); results.append({'index':i,'answer':answer,'expected':expected,'seconds':elapsed,'result':result});print(i,answer,expected,round(elapsed,3),flush=True)
(root/'results/laya-multilingual-pilot.json').write_text(json.dumps(results,ensure_ascii=False,indent=2,default=str),encoding='utf8')
print('mean',statistics.mean(x['seconds'] for x in results),'hours',statistics.mean(x['seconds'] for x in results)*18821/3600,flush=True)
