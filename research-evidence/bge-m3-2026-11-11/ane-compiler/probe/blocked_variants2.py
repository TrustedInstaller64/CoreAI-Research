import sys, asyncio, json, torch, torch.nn as nn
sys.path.insert(0,'/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src'); sys.path.insert(0,'.')
from probe_ane import _export_and_convert
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, SpecializationOptions

class BV2(nn.Module):
    def __init__(self, head_dim=64, block=8, no_tensor_split=False, no_mask_cat=False, no_q_cat=False, mode='online'):
        super().__init__(); self.hd=head_dim; self.bs=block; self.nts=no_tensor_split; self.nmc=no_mask_cat; self.nqc=no_q_cat; self.mode=mode
        self.register_buffer('_scale', torch.tensor(1.0, dtype=torch.float16))
    def _scores(self,q_stack,key,val,mask,lo,hi,c0,G):
        kk=(key[:,c0:c0+self.hd,:,lo:hi]*self._scale).squeeze(2)
        vv=val[:,c0:c0+self.hd,:,lo:hi].squeeze(2)
        mb=mask[:,lo:hi].permute(0,2,3,1)
        mm=torch.cat([mb]*G,dim=2) if not self.nmc else mb
        s=(q_stack.squeeze(1)@kk).unsqueeze(1)+mm
        return s,vv
    def forward(self,q,k,v,mask):
        hd,bs=self.hd,self.bs; ctx=k.shape[-1]; qs=q.split(hd,dim=1); nh=len(qs); nkv=k.shape[1]//hd; G=nh//nkv
        qp=[x.permute(0,2,3,1) for x in qs]; outs=[]
        for kv in range(nkv):
            c0=hd*kv; group=range(kv*G,(kv+1)*G)
            q_stack=torch.cat([qp[h] for h in group],dim=2) if not self.nqc else qp[kv]
            rows=q_stack.shape[2]; o=torch.zeros((1,rows,hd),dtype=q.dtype); den=torch.zeros((1,1,rows,1),dtype=q.dtype)
            if self.mode=='native':
                for lo in range(0,ctx,bs):
                    s,vv=self._scores(q_stack,k,v,mask,lo,min(lo+bs,ctx),c0,G)
                    p=torch.softmax(s,dim=-1); o=o+p.squeeze(1)@vv.transpose(1,2); den=den+p.sum(dim=-1,keepdim=True)
            elif self.mode=='twopass':
                M=torch.full((1,1,rows,1),-40000.0,dtype=q.dtype)
                for lo in range(0,ctx,bs):
                    s,_=self._scores(q_stack,k,v,mask,lo,min(lo+bs,ctx),c0,G)
                    M=torch.maximum(M,s.max(dim=-1,keepdim=True).values)
                for lo in range(0,ctx,bs):
                    s,vv=self._scores(q_stack,k,v,mask,lo,min(lo+bs,ctx),c0,G)
                    p=torch.exp(s-M)*0.35355339059327373; den=den+p.sum(dim=-1,keepdim=True); o=o+p.squeeze(1)@vv.transpose(1,2)
            else:
                m=torch.full((1,1,rows,1),-40000.0,dtype=q.dtype)
                for lo in range(0,ctx,bs):
                    s,vv=self._scores(q_stack,k,v,mask,lo,min(lo+bs,ctx),c0,G)
                    m_new=torch.maximum(m,s.max(dim=-1,keepdim=True).values); corr=torch.exp(m-m_new)
                    p=torch.exp(s-m_new)*0.35355339059327373; prev=den*corr; den=prev+p.sum(dim=-1,keepdim=True)
                    o=(o*prev.squeeze(1)+p.squeeze(1)@vv.transpose(1,2))/den.squeeze(1); m=m_new
            o=o/den.squeeze(1) if self.mode in ('native','twopass') else o
            if self.nts: outs.append(o.transpose(1,2).unsqueeze(2))
            else:
                for chunk in torch.tensor_split(o,G,dim=1): outs.append(chunk.transpose(1,2).unsqueeze(2))
        return torch.cat(outs,dim=1)

async def load_only(path):
    opts=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    async with AIModelAsset.load(path).executable(opts) as model:
        fn=model.load_function('main'); return True

def run(name,heads,**kw):
    hd=64; q=torch.randn(1,heads*hd,1,8,dtype=torch.float16); k=torch.randn(1,heads*hd,1,16,dtype=torch.float16); v=torch.randn(1,heads*hd,1,16,dtype=torch.float16)
    mask=torch.zeros(1,16,1,1,dtype=torch.float16); mask[...,8:,:,:]=-40000.0
    m=BV2(head_dim=hd,block=8,**kw).eval().to(torch.float16)
    try:
        path,stats=_export_and_convert(m,(q,k,v,mask),['q','k','v','mask'],name+'.aimodel')
        info={'name':name,'nodes':stats['nodes'],**kw}
        try: asyncio.run(load_only(path)); info['load_ok']=True
        except Exception as e: info['load_ok']=False; info['error']=f'{type(e).__name__}: {e}'
    except Exception as e: info={'name':name,'export_error':f'{type(e).__name__}: {e}'}
    print(json.dumps(info))

if __name__=='__main__':
    run('bv2_h16_native_orig',16,mode='native')
    run('bv2_h1_native_orig',1,mode='native')
    run('bv2_h16_twopass_all',16,mode='twopass',no_tensor_split=True,no_mask_cat=True,no_q_cat=True)
    run('bv2_h16_twopass_orig',16,mode='twopass')
    run('bv2_h1_twopass_all',1,mode='twopass',no_tensor_split=True,no_mask_cat=True,no_q_cat=True)
