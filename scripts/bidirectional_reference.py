"""Experimental BF16 reference backend with explicit bidirectional masks and GPU/RAM dispatch.

Uses the author's prompt and FP32 option-code readout. Gemma 4 keeps sliding
layers causal and makes only full-attention layers bidirectional, as basal does.
This backend is distinct from the author's CUDA graph runtime; report it as such.
"""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from accelerate import infer_auto_device_map, dispatch_model
from basal.prompt import render, letter_ids, model_format
from basal.gemma4 import text_model, offload_ple

INSTRUCTION = 'Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a.'

class BidirectionalReference:
    def __init__(self, path, example, gpu_gib=5, cpu_gib=24):
        path=Path(path)
        self.path=path
        self.meta=json.loads((path/'basal.json').read_text(encoding='utf-8'))
        if not self.meta.get('two_way'):
            raise ValueError('This reference profile is only for explicitly two-way checkpoints')
        if self.meta.get('bidir_layers') is not None or self.meta.get('prefix_bidir') or self.meta.get('dual'):
            raise ValueError('Selective/prefix/dual bidirectionality requires a separate implementation')
        self.fmt=model_format(path)
        self.tok=AutoTokenizer.from_pretrained(path)
        self.dev=torch.device('cuda:0')
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        print('Loading BF16 reference weights on CPU...',flush=True)
        model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map='cpu',attn_implementation='eager').eval()
        self.gemma=str(model.config.model_type).startswith('gemma4')
        if not self.gemma and model.config.model_type!='llama':
            raise ValueError('Unvalidated reference architecture')
        self.cfg=model.config.get_text_config() if hasattr(model.config,'get_text_config') else model.config
        self.softcap=getattr(self.cfg,'final_logit_softcapping',None)
        prompt=render(self.tok,example['question'],INSTRUCTION,example['answers'],fmt=self.fmt)
        self.codes=letter_ids(self.tok,prompt,6,fmt=self.fmt)
        if self.codes is None:raise ValueError('Option codes are not single tokens')
        self.head_rows=model.get_output_embeddings().weight.detach()[self.codes].float().to(self.dev)
        self.ple_bytes=offload_ple(model) if self.gemma else 0
        print('Host PLE bytes:',self.ple_bytes,flush=True)
        placement=infer_auto_device_map(model,max_memory={0:f'{gpu_gib}GiB','cpu':f'{cpu_gib}GiB'},
            no_split_module_classes=model._no_split_modules,dtype=torch.bfloat16)
        if 'disk' in placement.values():raise ValueError('Disk offload not enabled for this experiment')
        if self.gemma:
            # Text-only benchmark: unused media encoders stay in host memory.
            for prefix in ['model.vision_tower','model.audio_tower','model.embed_vision','model.embed_audio']:
                children=[k for k in placement if k==prefix or k.startswith(prefix+'.')]
                if children:
                    for key in children:del placement[key]
                    placement[prefix]='cpu'
        self.placement={k:str(v) for k,v in placement.items()}
        self.model=dispatch_model(model,device_map=placement,main_device=self.dev,skip_keys=['shared_kv_states'] if self.gemma else None).eval()
        self.lm=text_model(self.model) if self.gemma else self.model.model
        self.storage={'gpu_parameter_bytes':0,'cpu_parameter_bytes':0,'ple_cpu_bytes':self.ple_bytes}
        for name,param in self.model.named_parameters():
            matches=[k for k in placement if not k or name==k or name.startswith(k+'.')]
            key=max(matches,key=len)
            target=placement[key]
            self.storage['cpu_parameter_bytes' if str(target)=='cpu' else 'gpu_parameter_bytes']+=param.numel()*param.element_size()
        print('PLACEMENT',json.dumps(self.placement),flush=True)
        print('STORAGE',json.dumps(self.storage),flush=True)

    def ask(self,row):
        prompt=render(self.tok,row['question'],INSTRUCTION,row['answers'],fmt=self.fmt)
        codes=letter_ids(self.tok,prompt,len(row['answers']),fmt=self.fmt)
        if codes!=self.codes[:len(codes)]:raise ValueError('Option token ids changed')
        tokens=self.tok(prompt,add_special_tokens=False,return_tensors='pt').input_ids.to(self.dev)
        n=tokens.shape[1]
        if n>self.meta['two_way']['max_prompt'] or n>self.meta['two_way']['max_record']:
            raise ValueError('Prompt exceeds bidirectional checkpoint limit; refusing causal fallback')
        full=torch.zeros((1,1,n,n),dtype=torch.bfloat16,device=self.dev)
        mask=full
        if self.gemma:
            q=torch.arange(n,device=self.dev)[:,None];k=torch.arange(n,device=self.dev)[None,:]
            allowed=(q>=k)&((q-k)<self.cfg.sliding_window)
            sliding=torch.zeros_like(full).masked_fill(~allowed[None,None],torch.finfo(torch.bfloat16).min)
            mask={'full_attention':full,'sliding_attention':sliding}
        with torch.inference_mode():
            hidden=self.lm(input_ids=tokens,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state[:,-1]
            logits=F.linear(hidden.float(),self.head_rows[:len(row['answers'])])
            if not torch.isfinite(logits).all():raise ValueError('Non-finite decision logits')
            if self.softcap:logits=self.softcap*torch.tanh(logits/self.softcap)
            p=torch.softmax(logits,dim=-1)[0].float().cpu().tolist()
        return {'answer':chr(65+max(range(len(p)),key=p.__getitem__)),
                'probabilities':{chr(65+i):v for i,v in enumerate(p)},'prompt_tokens':n}
