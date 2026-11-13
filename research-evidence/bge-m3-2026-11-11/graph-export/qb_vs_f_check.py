#!/usr/bin/env python3
"""#34: Q-B (Bidi tiled) vs F (BlockedSDPA), same real weights/input/mask."""
import json, math
from pathlib import Path
import torch
from coreai_models.models.ios.xlmr_encoder import XLMRobertaEncoderLayerForiOS

CKPT=Path("downloads/bge-m3/model/pytorch_model.bin")

def prefix(sd):
    for p in ("","roberta."):
        if f"{p}encoder.layer.0.attention.self.query.weight" in sd: return p
    raise KeyError

def metrics(a,b):
    d=(a.float()-b.float()).abs(); mse=(d*d).mean().item()
    cos=torch.nn.functional.cosine_similarity(a.float().reshape(-1,a.shape[-1]), b.float().reshape(-1,b.shape[-1]), dim=-1).mean().item()
    return {"psnr_db": float("inf") if mse==0 else 10*math.log10(1/mse), "max_abs": d.max().item(), "cosine": cos}

def build(sd,p,layers,dtype,mode):
    mods=[]
    for i in range(layers):
        m=XLMRobertaEncoderLayerForiOS(1024,16,4096,block_size=1024,layer_norm_eps=1e-5,
            gelu_variant="reauthored",mask_mode="int32",attention_mode=mode,query_tile_size=256).to(dtype)
        m.load_hf_state_dict(sd,f"{p}encoder.layer.{i}."); mods.append(m.eval())
    return mods

def run(sd,p,layers,dtype,seq=1024,valid=896):
    torch.manual_seed(0)
    f=build(sd,p,layers,dtype,"blocked"); q=build(sd,p,layers,dtype,"bidi_tiled")
    x=torch.randn(1,1024,1,seq,dtype=dtype); mask=torch.ones(1,seq,dtype=torch.int32); mask[:,valid:]=0
    with torch.no_grad():
        a=x
        for m in f: a=m(a,mask)
        b=x
        for m in q: b=m(b,mask)
    return {"all":metrics(a,b),"valid":metrics(a[:,:,:,:valid],b[:,:,:,:valid])}

sd=torch.load(CKPT,map_location="cpu",mmap=True,weights_only=True); p=prefix(sd)
out={"checkpoint":str(CKPT),"prefix":p,"cases":{}}
for L in (1,4):
    for dn,dt in (("fp32",torch.float32),("fp16",torch.float16)):
        out["cases"][f"layers{L}_{dn}"]=run(sd,p,L,dt)
Path(__file__).with_name("qb_vs_f_report.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
