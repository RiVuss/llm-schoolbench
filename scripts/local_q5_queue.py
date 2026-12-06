"""Sequential local benchmark queue. Run --smoke first; rerun normally to resume."""
import argparse, os, subprocess, sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON=r'H:\VizIdeas-tools\basal-3.0.3-env\Scripts\python.exe'
HUB=Path('H:/HuggingFace/hub')
MODELS=[
 ('mini','Remek--basal-3.0-mini-GGUF','bf9e7b02a94c4a53554013f9ef87435cb97e23a7','basal-3.0-mini-Q5_K_M.gguf'),
 ('max','Remek--basal-3.0-max-GGUF','594f51554cd68ed7fa982a2145b50bdeac07b214','basal-3.0-max-Q5_K_M.gguf'),
 ('nano','Remek--basal-omni-2.0-nano-GGUF','9470f4231c7016694f8c9c3e30e68027a9fcced9','basal-omni-2.0-nano-Q5_K_M.gguf'),
 ('omni-mini','Remek--basal-omni-2.0-mini-GGUF','dd1b07aa28cd121ba4cb343c328073d66ef0e4b0','basal-omni-2.0-mini-Q5_K_M.gguf'),
 ('d3-mini-q4','ggml-org--vllm-d3-mini-GGUF','8b29fd3b87373ea85fa59cc2f26251c1591d771a','vllm-d3-mini-Q4_K_M.gguf'),
 ('laya-q8','russian-oracle--laya-multilingual-GGUF','a4d5c812458a214db8af75e416505200a38f8306','laya-multilingual-Q8_0.gguf')]
MODELS.sort(key=lambda x: ['mini','nano','d3-mini-q4','laya-q8','omni-mini','max'].index(x[0]))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--smoke',action='store_true');p.add_argument('--check',action='store_true');a=p.parse_args()
 env=os.environ.copy();env.update(PYTHONUTF8='1',HF_HOME='H:/HuggingFace',HF_HUB_OFFLINE='1',USE_TF='0')
 if a.smoke:env['SCHOOLBENCH_SMOKE']='1'
 else:env.pop('SCHOOLBENCH_SMOKE',None)
 for kind,repo,rev,file in MODELS:
  path=HUB/('models--'+repo)/'snapshots'/rev/file
  if not path.is_file() or path.stat().st_size==0:raise FileNotFoundError(path)
 if not Path('H:/VizIdeas-tools/llama-b12894-omni/llama.dll').is_file():raise FileNotFoundError('Patched llama.dll')
 print('All six model files and patched backend present.',flush=True)
 if a.check:return
 for n,(kind,repo,rev,file) in enumerate(MODELS,1):
  print(f'=== {n}/6: {kind} ===',flush=True)
  path=HUB/('models--'+repo)/'snapshots'/rev/file
  outdir=ROOT/'results'/(f'q5-two-way-{kind}-full' if kind in ('mini','max','nano','omni-mini') else kind+'-full')
  answers=outdir/'answers.jsonl'
  if not a.smoke and answers.exists():
   records=[json.loads(line) for line in answers.read_text(encoding='utf8').splitlines()]
   if len(records)==18821 and {r['index'] for r in records}==set(range(18821)):
    print(kind,'already complete; skipped',flush=True);continue
  if kind in ('mini','max','nano','omni-mini'):
   tokens=ROOT/f'results/q5-{kind}-full-tokens.json'
   if not tokens.exists():subprocess.run([PYTHON,'scripts/q5_prepare_full.py',kind],cwd=ROOT,env=env,check=True)
   runner='scripts/q5_full_native.py'
  else:runner='scripts/decision_gguf_full.py'
  with (ROOT/f'results/queue-{kind}-native.log').open('a',encoding='utf8') as log:
   subprocess.run([PYTHON,'-u',runner,kind,str(path)],cwd=ROOT,env=env,stderr=log,check=True)
 print('QUEUE COMPLETE',flush=True)
if __name__=='__main__':main()
