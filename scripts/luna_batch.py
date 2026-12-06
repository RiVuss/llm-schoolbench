"""Prepare, submit and retrieve the GPT-6 Luna Batch benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'llmzszl-test.jsonl'
OUT = ROOT / 'results' / 'luna6-batch-none'
PROMPT = 'Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a. W odpowiedzi ko\u0144cowej podaj tylko jej liter\u0119.'
MODEL = 'gpt-6-luna'

def rows():
    return [json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()]

def body(row):
    options = '\n'.join(f'{chr(65+i)}. {x}' for i, x in enumerate(row['answers']))
    letters = [chr(65+i) for i in range(len(row['answers']))]
    schema = {'type':'object','properties':{'answer':{'type':'string','enum':letters}},
              'required':['answer'],'additionalProperties':False}
    return {'model': MODEL, 'reasoning': {'effort': 'none'}, 'max_output_tokens': 32,
            'input': PROMPT + '\n\n' + row['question'] + '\n' + options,
            'text': {'format': {'type':'json_schema','name':'exam_answer','strict':True,'schema':schema}}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','submit','status','fetch'])
    a=p.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    state_file=OUT/'batch.json'; input_file=OUT/'input.jsonl'
    data=rows()
    if a.action=='prepare':
        if state_file.exists(): raise SystemExit('A batch is already recorded; do not overwrite its input.')
        with input_file.open('w',encoding='utf-8',newline='\n') as f:
            for i,row in enumerate(data):
                request={'custom_id':f'question-{i}','method':'POST','url':'/v1/responses','body':body(row)}
                f.write(json.dumps(request,ensure_ascii=False)+'\n')
        meta={'model':MODEL,'reasoning':'none','max_output_tokens':32,'count':len(data),
              'dataset_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),
              'input_sha256':hashlib.sha256(input_file.read_bytes()).hexdigest(),'prompt':PROMPT,
              'note':'Cloud Batch quality baseline; batch completion time is not local inference latency.'}
        (OUT/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'Prepared {len(data)} requests: {input_file} ({input_file.stat().st_size/1e6:.1f} MB)')
        return
    client=OpenAI()
    if a.action=='submit':
        if state_file.exists(): raise SystemExit('Batch already submitted; use status or fetch.')
        meta=json.loads((OUT/'metadata.json').read_text(encoding='utf-8'))
        if hashlib.sha256(input_file.read_bytes()).hexdigest()!=meta['input_sha256']:raise SystemExit('Input changed; prepare again.')
        with input_file.open('rb') as f: uploaded=client.files.create(file=f,purpose='batch')
        (OUT/'upload.json').write_text(json.dumps({'file_id':uploaded.id},indent=2),encoding='utf-8')
        batch=client.batches.create(input_file_id=uploaded.id,endpoint='/v1/responses',completion_window='24h',
                                    metadata={'project':'llm-schoolbench','profile':'luna6-none'})
        state_file.write_text(json.dumps({'batch_id':batch.id,'file_id':uploaded.id},indent=2),encoding='utf-8')
        print('Submitted:',batch.id,'status:',batch.status,'; computer may now be switched off.')
        return
    state=json.loads(state_file.read_text(encoding='utf-8'))
    batch=client.batches.retrieve(state['batch_id'])
    print('Batch:',batch.id,'status:',batch.status,'counts:',batch.request_counts)
    if a.action=='status':return
    if batch.status not in ('completed','failed','expired','cancelled'):
        print('Not finished yet.');return
    for label,file_id in [('output',batch.output_file_id),('errors',batch.error_file_id)]:
        if file_id:
            content=client.files.content(file_id).content
            (OUT/f'{label}.jsonl').write_bytes(content)
            print('Downloaded',label,len(content),'bytes')
    output=OUT/'output.jsonl'
    if not output.exists():return
    result={}; errors=0; input_tokens=0; output_tokens=0
    for line in output.read_text(encoding='utf-8').splitlines():
        item=json.loads(line); idx=int(item['custom_id'].removeprefix('question-'))
        if idx in result or not 0<=idx<len(data):raise ValueError('Duplicate or invalid custom_id')
        response=item.get('response') or {}; b=response.get('body') or {}; usage=b.get('usage') or {}
        input_tokens+=usage.get('input_tokens',0);output_tokens+=usage.get('output_tokens',0)
        texts=[c.get('text','') for m in b.get('output',[]) for c in m.get('content',[]) if c.get('type')=='output_text']
        try: answer=json.loads(''.join(texts)).get('answer')
        except (ValueError,AttributeError):answer=None
        valid=response.get('status_code')==200 and b.get('status')=='completed' and answer in [chr(65+i) for i in range(len(data[idx]['answers']))]
        expected=chr(65+data[idx]['correct_answer_index'])
        result[idx]={'index':idx,'answer':answer,'expected':expected,'correct':valid and answer==expected,
                     'status':'valid' if valid else 'invalid','input_tokens':usage.get('input_tokens'),
                     'output_tokens':usage.get('output_tokens')}
    with (OUT/'answers.jsonl').open('w',encoding='utf-8') as f:
        for idx in sorted(result): f.write(json.dumps(result[idx],ensure_ascii=False)+'\n')
    valid=sum(r['status']=='valid' for r in result.values()); correct=sum(r['correct'] for r in result.values())
    summary={'total_dataset':len(data),'returned':len(result),'valid':valid,'correct':correct,
             'missing':len(data)-len(result),'input_tokens':input_tokens,'output_tokens':output_tokens,
             'estimated_batch_usd':(input_tokens*0.05+output_tokens*0.25)/1e6}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Summary:',json.dumps(summary))

if __name__=='__main__':main()
