import sys, asyncio, json, torch, torch.nn as nn
sys.path.insert(0,'/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src'); sys.path.insert(0,'.')
from probe_ane import _export_and_convert, _summarize
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, SpecializationOptions

Q,K,D,BLK=8,16,8,8

class OS(nn.Module):
    """Pure online-softmax op chain (no attention bmm QK)."""
    def __init__(self, blocks=2, use_maximum=True, use_full=True, native=False, do_pv=True):
        super().__init__(); self.blocks=blocks; self.use_maximum=use_maximum; self.use_full=use_full; self.native=native; self.do_pv=do_pv
    def forward(self,s,v,mask):
        # s (1,1,Q,K), v (1,1,K,D), mask (1,1,1,K)
        o=torch.zeros(1,Q,D,dtype=s.dtype); den=torch.zeros(1,1,Q,1,dtype=s.dtype)
        m=torch.full((1,1,Q,1),-40000.0,dtype=s.dtype) if self.use_full else None
        step=K//self.blocks
        for b in range(self.blocks):
            sb=s[...,b*step:(b+1)*step]+mask[...,b*step:(b+1)*step]
            vb=v[...,b*step:(b+1)*step,:]
            if self.native:
                p=torch.softmax(sb,dim=-1)
                if self.do_pv: o=o+p.squeeze(1)@vb.squeeze(1)
                den=den+p.sum(dim=-1,keepdim=True); continue
            bmax=sb.max(dim=-1,keepdim=True).values
            m_new=torch.maximum(m,bmax) if (self.use_maximum and m is not None) else bmax
            corr=torch.exp(m-m_new) if m is not None else torch.ones_like(den)
            p=torch.exp(sb-m_new)*0.35355339059327373
            prev=den*corr; den=prev+p.sum(dim=-1,keepdim=True)
            if self.do_pv:
                pv=p.squeeze(1)@vb.squeeze(1)
                o=(o*prev.squeeze(-1)+pv)/den.squeeze(-1)
            m=m_new
        return o if self.do_pv else den

VARIANTS={
 'os_exact_2blk': dict(blocks=2),
 'os_exact_1blk': dict(blocks=1),
 'os_no_maximum': dict(blocks=2,use_maximum=False),
 'os_no_full': dict(blocks=2,use_full=False),
 'os_native_softmax': dict(blocks=2,native=True),
 'os_exp_sum_only': dict(blocks=2,do_pv=False),
}

async def load_only(path):
    opts=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    async with AIModelAsset.load(path).executable(opts) as model:
        fn=model.load_function('main'); return list(fn.desc.input_names)

def main(which=None):
    torch.manual_seed(0)
    s=torch.randn(1,1,Q,K,dtype=torch.float16); v=torch.randn(1,1,K,D,dtype=torch.float16)
    mask=torch.zeros(1,1,1,K,dtype=torch.float16); mask[...,K//2:]=-40000.0
    for name,kw in VARIANTS.items():
        if which and name!=which: continue
        try:
            path,stats=_export_and_convert(OS(**kw),(s,v,mask),['s','v','mask'],name+'.aimodel')
            info={'name':name,'nodes':stats['nodes'],'rank':stats['max_rank'],'ops':stats['ops_top']}
            try:
                ins=asyncio.run(load_only(path)); info['load_ok']=True; info['inputs']=ins
            except Exception as e:
                info['load_ok']=False; info['error']=f'{type(e).__name__}: {e}'
            print(json.dumps(info))
        except Exception as e:
            print(json.dumps({'name':name,'export_error':f'{type(e).__name__}: {e}'}))

if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else None)
