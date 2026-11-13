import sys, asyncio, json, torch, torch.nn as nn
sys.path.insert(0,'/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src'); sys.path.insert(0,'.')
from probe_ane import _export_and_convert
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, SpecializationOptions
H,D=16,64

class VecBlocked(nn.Module):
    def __init__(self, block=8):
        super().__init__(); self.block=block
        self.register_buffer('_scale', torch.tensor(D**-0.5, dtype=torch.float16))
    def forward(self,q,k,v,mask):
        Q=q.shape[-1]; ctx=k.shape[-1]; B=self.block
        qh=q.reshape(1,H,D,Q).permute(0,1,3,2)      # (1,H,Q,D)
        kh=k.reshape(1,H,D,ctx).permute(0,1,3,2)    # (1,H,ctx,D)
        vh=v.reshape(1,H,D,ctx).permute(0,1,3,2)    # (1,H,ctx,D)
        m=torch.full((1,H,Q,1),-40000.0,dtype=q.dtype); den=torch.zeros((1,H,Q,1),dtype=q.dtype)
        o=torch.zeros((1,H,Q,D),dtype=q.dtype)
        for lo in range(0,ctx,B):
            hi=min(lo+B,ctx)
            s=(qh@kh[:,:,lo:hi,:].transpose(-1,-2))*self._scale+mask[:,lo:hi].permute(0,2,3,1)
            m_new=torch.maximum(m,s.max(dim=-1,keepdim=True).values)
            corr=torch.exp(m-m_new); p=torch.exp(s-m_new)*self._scale
            prev=den*corr; den=prev+p.sum(dim=-1,keepdim=True)
            o=(o*prev+p@vh[:,:,lo:hi,:])/den; m=m_new
        return o.permute(0,1,3,2).reshape(1,H*D,1,Q)

async def load_only(path):
    opts=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    async with AIModelAsset.load(path).executable(opts) as model:
        model.load_function('main'); return True

def run(name,q_len,ctx,block):
    q=torch.randn(1,H*D,1,q_len,dtype=torch.float16); k=torch.randn(1,H*D,1,ctx,dtype=torch.float16); v=torch.randn(1,H*D,1,ctx,dtype=torch.float16)
    mask=torch.zeros(1,ctx,1,1,dtype=torch.float16); mask[...,ctx//2:,:,:]=-40000.0
    m=VecBlocked(block).eval().to(torch.float16)
    try:
        path,stats=_export_and_convert(m,(q,k,v,mask),['q','k','v','mask'],name+'.aimodel')
        info={'name':name,'q':q_len,'ctx':ctx,'block':block,'nodes':stats['nodes'],'rank':stats['max_rank'],'ops':stats['ops_top']}
        try: asyncio.run(load_only(path)); info['load_ok']=True
        except Exception as e: info['load_ok']=False; info['error']=f'{type(e).__name__}: {e}'
    except Exception as e: info={'name':name,'export_error':f'{type(e).__name__}: {e}'}
    print(json.dumps(info))

if __name__=='__main__':
    run('vec_blocked_tiny',8,16,8)
    run('vec_blocked_q8192_b1024',8192,8192,1024)
