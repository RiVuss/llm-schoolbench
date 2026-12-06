import json,sys
from pathlib import Path
from transformers import AutoTokenizer
from basal.prompt import render,letter_ids,model_format
root=Path(__file__).resolve().parents[1]; kind=sys.argv[1]
profiles={
 'mini':('basal-3.0-mini','a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d','night-v3-basal3-mini-bf16-n30-seed42/answers.jsonl'),
 'nano':('basal-omni-2.0-nano','2702c64c4528d3dbe925e1aa5a6c38d80f245a0a','omni2-nano-bf16-ple-pilot/pilot.json'),
 'omni-mini':('basal-omni-2.0-mini','b2c623e05d1ffa6f6d21d8dd0b2fd03df5a0ef60','night-v3-omni2-mini-bf16-n10-seed42/answers.jsonl')}
name,rev,source=profiles[kind];path=Path('H:/HuggingFace/hub')/('models--Remek--'+name)/'snapshots'/rev
tok=AutoTokenizer.from_pretrained(path);fmt=model_format(path)
rows=[json.loads(x) for x in (root/'data/llmzszl-test.jsonl').read_text(encoding='utf-8').splitlines()]
refpath=root/'results'/source
ref=json.loads(refpath.read_text(encoding='utf-8'))['answers'] if source.endswith('pilot.json') else [json.loads(x) for x in refpath.read_text(encoding='utf-8').splitlines()]
out=[]
for item in ref[:10]:
 row=rows[item['index']];prompt=render(tok,row['question'],'Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a.',row['answers'],fmt=fmt)
 out.append({'index':item['index'],'reference':item['answer'],'expected':chr(65+row['correct_answer_index']),'ids':tok(prompt,add_special_tokens=False).input_ids,'codes':letter_ids(tok,prompt,len(row['answers']),fmt=fmt)})
(root/f'results/q5-{kind}-tokens.json').write_text(json.dumps(out),encoding='utf-8')
print(kind,len(out),flush=True)
