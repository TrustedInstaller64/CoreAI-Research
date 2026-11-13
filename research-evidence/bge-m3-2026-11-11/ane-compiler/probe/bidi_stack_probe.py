import sys, asyncio, json, torch
sys.path.insert(0,'/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src'); sys.path.insert(0,'.')
from probe_ane import _export_and_convert, _summarize, _run_os_runtime
from coreai_models.primitives.ios.bidirectional_sdpa import BidirectionalSDPA
import torch.nn as nn

class BidiStack(nn.Module):
    def __init__(self, layers=4, q_chunk=576):
        super().__init__(); self.sd=[BidirectionalSDPA(16,64,q_chunk) for _ in range(layers)]
    def forward(self,q,k,v,mask):
        x=q
        for sd in self.sd: x=sd(x,k,v,mask)
        return x

def main(n=4, q=256, key=8192):
    torch.manual_seed(0)
    m=BidiStack(n).eval().to(torch.float16)
    qq=torch.randn(1,1024,1,q,dtype=torch.float16)
    kk=torch.randn(1,1024,1,key,dtype=torch.float16)
    vv=torch.randn(1,1024,1,key,dtype=torch.float16)
    mask=torch.zeros(1,1,1,key,dtype=torch.float16); mask[...,key//2:]=-40000.0
    with torch.no_grad(): ref=m(qq,kk,vv,mask)
    name=f'bidi_stack{n}_q{q}_k{key}'
    path,stats=_export_and_convert(m,(qq,kk,vv,mask),['q','k','v','mask'],name+'.aimodel')
    _run_os_runtime(path,{'q':qq,'k':kk,'v':vv,'mask':mask},ref)
    print(json.dumps({'name':name,'asset':str(path),'graph':stats,'summary':_summarize(path)},indent=2)[:4000])

if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 4)
