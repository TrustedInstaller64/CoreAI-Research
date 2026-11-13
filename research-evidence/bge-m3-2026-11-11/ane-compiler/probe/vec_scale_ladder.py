import sys, asyncio, json, time, torch, resource
sys.path.insert(0,'/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src'); sys.path.insert(0,'.')
from probe_ane import _export_and_convert
from vec_blocked_probe import VecBlocked
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, SpecializationOptions
H,D,S,B=16,64,8192,256

async def load_only(path):
    opts=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    t=time.monotonic()
    async with AIModelAsset.load(path).executable(opts) as model:
        model.load_function('main')
    return round(time.monotonic()-t,2)

def run(q_len):
    q=torch.randn(1,H*D,1,q_len,dtype=torch.float16); k=torch.randn(1,H*D,1,S,dtype=torch.float16); v=torch.randn(1,H*D,1,S,dtype=torch.float16)
    mask=torch.zeros(1,S,1,1,dtype=torch.float16); mask[...,S//2:,:,:]=-40000.0
    name=f'vec_scale_q{q_len}_k{S}_b{B}'
    path,stats=_export_and_convert(VecBlocked(B).eval().to(torch.float16),(q,k,v,mask),['q','k','v','mask'],name+'.aimodel')
    out={'name':name,'nodes':stats['nodes'],'rank':stats['max_rank'],'liveness_mb':stats['unfused_liveness_peak_mb']}
    try: out['load_s']=asyncio.run(load_only(path)); out['load_ok']=True
    except Exception as e: out['load_ok']=False; out['error']=f'{type(e).__name__}: {e}'
    print(json.dumps(out),flush=True)

if __name__=='__main__':
    for q in (256,512,1024,2048,4096,8192): run(q)
