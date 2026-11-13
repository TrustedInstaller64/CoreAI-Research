import sys, asyncio, json, torch, torch.nn as nn
sys.path.insert(0,'/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src'); sys.path.insert(0,'.')
from probe_ane import _export_and_convert
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, SpecializationOptions
from coreai_models.primitives.ios.gelu import gelu_ane
from coreai_models.primitives.ios.layer_norm import LayerNormReauthored
H,D=16,64

class VecBlocked(nn.Module):
    def __init__(self, block):
        super().__init__(); self.block=block; self.register_buffer('_scale', torch.tensor(D**-0.5,dtype=torch.float16))
    def forward(self,q,k,v,mask):
        Q=q.shape[-1]; ctx=k.shape[-1]; B=self.block
        qh=q.reshape(1,H,D,Q).permute(0,1,3,2); kh=k.reshape(1,H,D,ctx).permute(0,1,3,2); vh=v.reshape(1,H,D,ctx).permute(0,1,3,2)
        m=torch.full((1,H,Q,1),-40000.0,dtype=q.dtype); den=torch.zeros((1,H,Q,1),dtype=q.dtype); o=torch.zeros((1,H,Q,D),dtype=q.dtype)
        for lo in range(0,ctx,B):
            hi=min(lo+B,ctx); s=(qh@kh[:,:,lo:hi,:].transpose(-1,-2))+mask[:,lo:hi].permute(0,2,3,1)
            m_new=torch.maximum(m,s.max(dim=-1,keepdim=True).values); corr=torch.exp(m-m_new); p=torch.exp(s-m_new)
            prev=den*corr; den=prev+p.sum(dim=-1,keepdim=True); o=(o*prev+p@vh[:,:,lo:hi,:])/den; m=m_new
        return o.permute(0,1,3,2).reshape(1,H*D,1,Q)

class VecLayer(nn.Module):
    def __init__(self, block):
        super().__init__(); self.ln1=LayerNormReauthored(1024,1e-5); self.ln2=LayerNormReauthored(1024,1e-5)
        self.qkv=nn.Conv2d(1024,3072,1); self.o=nn.Conv2d(1024,1024,1); self.up=nn.Conv2d(1024,4096,1); self.down=nn.Conv2d(4096,1024,1)
        self.att=VecBlocked(block)
    def forward(self,x,mask):
        h=self.ln1(x); qkv=self.qkv(h); q,k,v=qkv[:,:1024],qkv[:,1024:2048],qkv[:,2048:]
        x=x+self.o(self.att(q,k,v,mask)); h=self.ln2(x)
        return x+self.down(gelu_ane(self.up(h)))

async def load_only(path):
    opts=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    async with AIModelAsset.load(path).executable(opts) as model: model.load_function('main'); return True

def run(name, model, inputs, names):
    try:
        path,stats=_export_and_convert(model,inputs,names,name+'.aimodel')
        info={'name':name,'nodes':stats['nodes'],'rank':stats['max_rank'],'liveness_mb':stats['unfused_liveness_peak_mb'],'ops':stats['ops_top']}
        try: asyncio.run(load_only(path)); info['load_ok']=True
        except Exception as e: info['load_ok']=False; info['error']=f'{type(e).__name__}: {e}'
    except Exception as e: info={'name':name,'export_error':f'{type(e).__name__}: {e}'}
    print(json.dumps(info))

if __name__=='__main__':
    S=8192
    for b in (256,512):
        q=torch.randn(1,1024,1,S,dtype=torch.float16); k=torch.randn(1,1024,1,S,dtype=torch.float16); v=torch.randn(1,1024,1,S,dtype=torch.float16)
        mask=torch.zeros(1,S,1,1,dtype=torch.float16); mask[...,S//2:,:,:]=-40000.0
        run(f'vec_blocked_q8192_b{b}',VecBlocked(b).eval().to(torch.float16),(q,k,v,mask),['q','k','v','mask'])
    x=torch.randn(1,1024,1,S,dtype=torch.float16); mask=torch.zeros(1,S,1,1,dtype=torch.float16); mask[...,S//2:,:,:]=-40000.0
    run('vec_layer_q8192_b256',VecLayer(256).eval().to(torch.float16),(x,mask),['hidden_states','attention_mask'])
