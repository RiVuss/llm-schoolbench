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
kind=sys.argv[1]; mp=fn('llama_model_default_params',[],MP)();mp.gpu=(-1 if kind=='nano' else 28)
cp=fn('llama_context_default_params',[],CP)();cp.n_ctx=4096;cp.n_batch=1024;cp.n_ubatch=1024;cp.threads=8;cp.threads_batch=8
model=fn('llama_model_load_from_file',[c.c_char_p,MP],P)(os.fsencode(sys.argv[2]),mp)
if not model: raise RuntimeError('model loading failed')
ctx=fn('llama_init_from_model',[P,CP],P)(model,cp)
if not ctx: raise RuntimeError('context loading failed')
fn('llama_set_causal_attn',[P,B],None)(ctx,False)
print('causal:',fn('llama_get_causal_attn',[P],B)(ctx),flush=True)
mem=fn('llama_get_memory',[P],P)(ctx);clear=fn('llama_memory_clear',[P,B],None);batch=fn('llama_batch_get_one',[c.POINTER(I),I],Batch);decode=fn('llama_decode',[P,Batch],I);logits=fn('llama_get_logits_ith',[P,I],c.POINTER(F))
root=Path(__file__).resolve().parents[1]
ref=json.loads((root/f'results/q5-{kind}-tokens.json').read_text(encoding='utf-8'))
out=[]
for item in ref:
 ids=item['ids']; codes=item['codes']
 arr=(I*len(ids))(*ids);clear(mem,True);start=time.perf_counter();rc=decode(ctx,batch(arr,len(ids)));elapsed=time.perf_counter()-start
 if rc:raise RuntimeError('decode failed '+str(rc))
 l=logits(ctx,-1); values=[l[k] for k in codes];answer=chr(65+max(range(len(values)),key=values.__getitem__))
 result={'index':item['index'],'answer':answer,'reference':item['reference'],'expected':item['expected'],'seconds':elapsed,'tokens':len(ids),'scores':values};out.append(result);print(json.dumps(result),flush=True)
(root/f'results/q5-{kind}-densebidi-pilot.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('matches',sum(x['answer']==x['reference'] for x in out),'of',len(out),'projected hours',statistics.mean(x['seconds'] for x in out)*18821/3600,flush=True)






fn('llama_free',[P],None)(ctx)
fn('llama_model_free',[P],None)(model)
fn('llama_backend_free',[],None)()

