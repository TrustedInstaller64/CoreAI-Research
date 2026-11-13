import sys, asyncio, json, torch, torch.nn as nn
sys.path.insert(0,'/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src'); sys.path.insert(0,'.')
from probe_ane import _export_and_convert, _summarize, _graph_stats
from coreai_models.primitives.ios.bidirectional_sdpa import BidirectionalSDPA
from coreai_models.primitives.ios.gelu import gelu_ane
from coreai_models.primitives.ios.layer_norm import LayerNormReauthored

class BidiLayer(nn.Module):
    def __init__(self, tile=256):
        super().__init__(); self.tile=tile
        self.ln1=LayerNormReauthored(1024,1e-5); self.ln2=LayerNormReauthored(1024,1e-5)
        self.qkv=nn.Conv2d(1024,3072,1); self.o=nn.Conv2d(1024,1024,1)
        self.up=nn.Conv2d(1024,4096,1); self.down=nn.Conv2d(4096,1024,1)
        self.sdpa=BidirectionalSDPA(16,64,576)
    def forward(self,x,mask):
        S=x.shape[3]; h=self.ln1(x)
        qkv=self.qkv(h); q,k,v=qkv[:,:1024],qkv[:,1024:2048],qkv[:,2048:]
        outs=[]
        for s in range(0,S,self.tile):
            outs.append(self.sdpa(q[:,:,:,s:s+self.tile],k,v,mask))
        a=torch.cat(outs,dim=3)
        x=x+self.o(a); h=self.ln2(x)
        return x+self.down(gelu_ane(self.up(h)))

def main():
    torch.manual_seed(0)
    m=BidiLayer().eval().to(torch.float16)
    S=8192
    x=torch.randn(1,1024,1,S,dtype=torch.float16)
    mask=torch.zeros(1,1,1,S,dtype=torch.float16); mask[...,S//2:]=-40000.0
    # export only; no full forward reference (load-only probe)
    path,stats=_export_and_convert(m,(x,mask),['hidden_states','attention_mask'],'bidi_layer_s8192_t256.aimodel')
    print(json.dumps({'asset':str(path),'graph':stats},indent=2)[:6000])

if __name__=='__main__': main()
