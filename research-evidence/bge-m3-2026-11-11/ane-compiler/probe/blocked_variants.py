import sys, asyncio, json, torch, torch.nn as nn
sys.path.insert(0,'/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src'); sys.path.insert(0,'.')
from probe_ane import _export_and_convert
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, SpecializationOptions

class BlockedVariant(nn.Module):
    def __init__(self, head_dim=64, block=8, no_tensor_split=False, no_mask_cat=False, no_q_cat=False, no_online=False, scale=1.0):
        super().__init__(); self.head_dim=head_dim; self.block=block
        self.no_tensor_split=no_tensor_split; self.no_mask_cat=no_mask_cat; self.no_q_cat=no_q_cat; self.no_online=no_online
        self.register_buffer('_scale', torch.tensor(scale, dtype=torch.float16))
    def forward(self,q,k,v,mask):
        hd,bs=self.head_dim,self.block; ctx=k.shape[-1]
        qs=q.split(hd,dim=1); nh=len(qs); nkv=k.shape[1]//hd; G=nh//nkv
        qp=[x.permute(0,2,3,1) for x in qs]
        outs=[]
        for kv in range(nkv):
            c0=hd*kv; group=range(kv*G,(kv+1)*G)
            q_stack=torch.cat([qp[h] for h in group],dim=2) if not self.no_q_cat else qp[kv]
            rows=q_stack.shape[2]
            m=torch.full((1,1,rows,1),-40000.0,dtype=q.dtype); den=torch.zeros((1,1,rows,1),dtype=q.dtype)
            o=torch.zeros((1,rows,hd),dtype=q.dtype)
            for lo in range(0,ctx,bs):
                hi=min(lo+bs,ctx)
                key_c=k[:,c0:c0+hd,:,:]; val_c=v[:,c0:c0+hd,:,:]; mask_c=mask
                kk=(key_c[:,:,:,lo:hi]*self._scale).squeeze(2)
                vv=val_c[:,:,:,lo:hi].squeeze(2)
                mblock=mask_c[:,lo:hi].permute(0,2,3,1)
                mm=torch.cat([mblock]*G,dim=2) if not self.no_mask_cat else mblock
                s=(q_stack.squeeze(1)@kk).unsqueeze(1)+mm
                if self.no_online:
                    p=torch.softmax(s,dim=-1)
                    o=o+p.squeeze(1)@vv.transpose(1,2)
                    continue
                m_new=torch.maximum(m,s.max(dim=-1,keepdim=True).values)
                corr=torch.exp(m-m_new); p=torch.exp(s-m_new)*0.35355339059327373
                prev=den*corr; den=prev+p.sum(dim=-1,keepdim=True)
                pv=p.squeeze(1)@vv.transpose(1,2)
                o=(o*prev.squeeze(1)+pv)/den.squeeze(1); m=m_new
            if self.no_tensor_split:
                outs.append(o.transpose(1,2).unsqueeze(2))
            else:
                for chunk in torch.tensor_split(o,G,dim=1): outs.append(chunk.transpose(1,2).unsqueeze(2))
        return torch.cat(outs,dim=1)

async def load_only(path):
    opts=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    async with AIModelAsset.load(path).executable(opts) as model:
        fn=model.load_function('main'); return list(fn.desc.input_names)

def run(name, heads, **kw):
    hd=64; q=torch.randn(1,heads*hd,1,8,dtype=torch.float16)
    k=torch.randn(1,heads*hd,1,16,dtype=torch.float16); v=torch.randn(1,heads*hd,1,16,dtype=torch.float16)
    mask=torch.zeros(1,16,1,1,dtype=torch.float16); mask[...,8:,:,:]=-40000.0
    m=BlockedVariant(head_dim=hd,block=8,**kw).eval().to(torch.float16)
    try:
        path,stats=_export_and_convert(m,(q,k,v,mask),['q','k','v','mask'],name+'.aimodel')
        info={'name':name,'heads':heads,'nodes':stats['nodes'],'ops':stats['ops_top'],**kw}
        try: asyncio.run(load_only(path)); info['load_ok']=True
        except Exception as e: info['load_ok']=False; info['error']=f'{type(e).__name__}: {e}'
    except Exception as e:
        info={'name':name,'export_error':f'{type(e).__name__}: {e}'}
    print(json.dumps(info))

if __name__=='__main__':
    run('bv_h1_orig',1)
    run('bv_h1_nosplit',1,no_tensor_split=True)
    run('bv_h1_nocats',1,no_mask_cat=True,no_q_cat=True)
    run('bv_h1_all',1,no_tensor_split=True,no_mask_cat=True,no_q_cat=True)
    run('bv_h16_nosplit',16,no_tensor_split=True)
    run('bv_h16_all_native',16,no_tensor_split=True,no_mask_cat=True,no_q_cat=True,no_online=True)
