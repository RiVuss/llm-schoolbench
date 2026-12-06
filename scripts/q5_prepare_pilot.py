import json
from pathlib import Path
from transformers import AutoTokenizer
from basal.prompt import render,letter_ids,model_format
root=Path(__file__).resolve().parents[1]; path=Path(r'H:\HuggingFace\hub\models--Remek--basal-3.0-max\snapshots\edf6d178727b34e95699da7247d052ab002f5646')
tok=AutoTokenizer.from_pretrained(path);fmt=model_format(path)
rows=[json.loads(x) for x in (root/'data/llmzszl-test.jsonl').read_text(encoding='utf-8').splitlines()]
ref=[json.loads(x) for x in (root/'results/night-v3-basal3-max-bf16-n30-seed42/answers.jsonl').read_text(encoding='utf-8').splitlines()]
out=[]
for item in ref:
 row=rows[item['index']];prompt=render(tok,row['question'],'Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a.',row['answers'],fmt=fmt)
 out.append({'index':item['index'],'reference':item['answer'],'ids':tok(prompt,add_special_tokens=False).input_ids,'codes':letter_ids(tok,prompt,len(row['answers']),fmt=fmt)})
(root/'results/q5-pilot-tokens.json').write_text(json.dumps(out),encoding='utf-8')

