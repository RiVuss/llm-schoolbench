"""Experimental two-way llama.cpp Q5 pilot; compares existing BF16 answers."""
import ctypes as c, os, sys, json, time, statistics
from pathlib import Path
os.add_dll_directory(r'H:\VizIdeas-tools\llama-b12894-omni')
lib=c.CDLL(r'H:\VizIdeas-tools\llama-b12894-omni\llama.dll')
P=c.c_void_p; I=c.c_int32; U=c.c_uint32; F=c.c_float; B=c.c_bool; Z=c.c_size_t
class MP(c.Structure):
 _fields_=[('devices',P),('overrides',P),('gpu',I),('split',I),('load',I),('lazy',I),('main',I),('tensor_split',P),('progress',P),('userdata',P),('kv',P),('vocab',B),('check',B),('extra',B),('nohost',B),('noalloc',B),('mtp',B)]
class CP(c.Structure):
 _fields_=[('n_ctx',U),('n_batch',U),('n_ubatch',U),('n_seq',U),('n_rs',U),('n_out',U),('n_out_seq',U),('threads',I),('threads_batch',I),('ctx_type',I),('rope_type',I),('pool',I),('attention',I),('flash',I),('rope_base',F),('rope_scale',F),('yarn_ext',F),('yarn_attn',F),('yarn_fast',F),('yarn_slow',F),('yarn_ctx',U),('cb',P),('cbdata',P),('type_k',I),('type_v',I),('moe_size',Z),('moe_share',F),('abort',P),('abortdata',P),('embeddings',B),('offload',B),('no_perf',B),('op_offload',B),('swa',B),('kv_unified',B),('samplers',P),('n_samplers',Z),('other',P)]
class Batch(c.Structure):
 _fields_=[('n',I),('token',P),('embd',P),('pos',P),('nseq',P),('seq',P),('logits',P)]
def fn(name,args,ret):
 f=getattr(lib,name);f.argtypes=args;f.restype=ret;return f
ggml=c.CDLL(r'H:\VizIdeas-tools\llama-b12894-omni\ggml.dll'); ggml.ggml_backend_load_all_from_path.argtypes=[c.c_char_p]; ggml.ggml_backend_load_all_from_path(os.fsencode(r'H:\VizIdeas-tools\llama-b12894-omni')); fn('llama_backend_init',[],None)()
kind=sys.argv[1]; mp=fn('llama_model_default_params',[],MP)();mp.gpu=(-1 if kind in ('nano','mini') else 28)
cp=fn('llama_context_default_params',[],CP)();cp.n_ctx=4096;cp.n_batch=1024;cp.n_ubatch=1024;cp.threads=8;cp.threads_batch=8
model=fn('llama_model_load_from_file',[c.c_char_p,MP],P)(os.fsencode(sys.argv[2]),mp)
if not model: raise RuntimeError('model loading failed')
ctx=fn('llama_init_from_model',[P,CP],P)(model,cp)
if not ctx: raise RuntimeError('context loading failed')
fn('llama_set_causal_attn',[P,B],None)(ctx,False)
print('causal:',fn('llama_get_causal_attn',[P],B)(ctx),flush=True)
mem=fn('llama_get_memory',[P],P)(ctx);clear=fn('llama_memory_clear',[P,B],None);batch=fn('llama_batch_get_one',[c.POINTER(I),I],Batch);decode=fn('llama_decode',[P,Batch],I);logits=fn('llama_get_logits_ith',[P,I],c.POINTER(F))
root=Path(__file__).resolve().parents[1]
ref=json.loads((root/f'results/q5-{kind}-full-tokens.json').read_text(encoding='utf-8'))

import hashlib, math
ref=ref[:3] if os.environ.get('SCHOOLBENCH_SMOKE') else ref
outdir=root/'results'/(f'q5-two-way-{kind}-'+('smoke' if os.environ.get('SCHOOLBENCH_SMOKE') else 'full'));outdir.mkdir(exist_ok=True)
meta={'profile':kind,'model_path':sys.argv[2],'runtime':'llama-b12894 patched Gemma dense-only bidirectional','gpu_layers':mp.gpu,'dataset_sha256':hashlib.sha256((root/'data/llmzszl-test.jsonl').read_bytes()).hexdigest(),'tokens_sha256':hashlib.sha256((root/f'results/q5-{kind}-full-tokens.json').read_bytes()).hexdigest(),'library_sha256':hashlib.sha256(Path(r'H:/VizIdeas-tools/llama-b12894-omni/llama.dll').read_bytes()).hexdigest(),'reading':'two-way, sliding layers causal','orders':1,'calibration':False}
m=outdir/'metadata.json'
if m.exists() and json.loads(m.read_text(encoding='utf8'))!=meta:raise ValueError('Resume metadata differs')
m.write_text(json.dumps(meta,indent=2),encoding='utf8')
output=outdir/'answers.jsonl';done={}
if output.exists():
 for line in output.read_text(encoding='utf8').splitlines():
  row=json.loads(line)
  if row['index'] in done:raise ValueError('Duplicate index')
  done[row['index']]=row
print(kind,'saved',len(done),'/',len(ref),flush=True)
try:
 with output.open('a',encoding='utf8',buffering=1) as f:
  for item in ref:
   if item['index'] in done:continue
   ids=item['ids'];codes=item['codes']
   if not 0<len(ids)<=1024:raise ValueError('Prompt does not fit physical batch')
   arr=(I*len(ids))(*ids);clear(mem,True);start=time.perf_counter();rc=decode(ctx,batch(arr,len(ids)));elapsed=time.perf_counter()-start
   if rc:raise RuntimeError('decode failed '+str(rc))
   l=logits(ctx,-1)
   if not l:raise RuntimeError('Missing logits')
   values=[l[k] for k in codes]
   if not all(math.isfinite(v) for v in values):raise RuntimeError('Nonfinite logits')
   answer=chr(65+max(range(len(values)),key=values.__getitem__))
   row={'index':item['index'],'answer':answer,'expected':item['expected'],'correct':answer==item['expected'],'seconds':elapsed,'prompt_tokens':len(ids),'status':'valid'}
   f.write(json.dumps(row)+'\n');done[row['index']]=row
   n=len(done)
   if (n<=100 and n%10==0) or n%100==0 or n==len(ref):
    mean=statistics.mean(v['seconds'] for v in done.values());print(kind,f'{n}/{len(ref)}',f'correct {sum(v["correct"] for v in done.values())}',f'{mean:.3f}s/q',f'ETA {(len(ref)-n)*mean/3600:.1f}h',flush=True)
 summary={'n':len(done),'correct':sum(v['correct'] for v in done.values()),'seconds':sum(v['seconds'] for v in done.values())}
 (outdir/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(summary,flush=True)
finally:
 fn('llama_free',[P],None)(ctx)
 fn('llama_model_free',[P],None)(model)
 fn('llama_backend_free',[],None)()
