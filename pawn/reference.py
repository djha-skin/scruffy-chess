"""Offline Pawn checkpoint packer and independent FP32 NumPy reference.

Original architecture: d3xvn/pawn, MIT, commit c93ffef83e51498d5139d794e66a58f93e3e614d.
This converter has no MLX dependency. It exactly expands stored BF16 to FP32;
the original MLX inference uses BF16 in the body and FP32 in its heads, so the
NumPy reference verifies the FP32 interpretation, not MLX bit-for-bit.
No model weights are committed. Run against the published safetensors file.
"""
import hashlib
import json
import math
import pathlib
import re
import struct
import sys
import numpy as np

EXPECTED = {"dim":96,"layers":8,"heads":4,"mlp_mult":2.0,"gab":True,
            "gab_pool":4,"gab_hidden":32,"gab_templates":16,"policy_dim":32,"value_dim":8}
EXPECTED_5M = {"dim":192,"layers":12,"heads":6,"mlp_mult":2.0,"gab":True,
               "gab_pool":6,"gab_hidden":48,"gab_templates":24,"policy_dim":48,"value_dim":12,
               "gab_learned_proj":True,"rel_pos_2d":True,"promo_head":False,"halfmove":False,"wdl":True}
def read_checkpoint(path):
    data=path.read_bytes()
    n=struct.unpack_from("<Q",data)[0]
    header=json.loads(data[8:8+n])
    weights={}
    for key,entry in header.items():
        if key=="__metadata__": continue
        assert re.fullmatch(r"[a-zA-Z0-9_.]+",key)
        a,b=entry["data_offsets"]; shape=entry["shape"]
        raw=memoryview(data)[8+n+a:8+n+b]
        if entry["dtype"]=="BF16":
            arr=(np.frombuffer(raw,dtype="<u2").astype("<u4")<<16).view("<f4")
        elif entry["dtype"]=="F32": arr=np.frombuffer(raw,dtype="<f4")
        else: raise ValueError(entry["dtype"])
        assert arr.size==math.prod(shape)
        weights[key]=arr.reshape(shape).copy()
    assert sum(w.size for w in weights.values()) in (942057,4959671)
    return weights

def pack(w,out):
    out.mkdir(parents=True,exist_ok=True)
    lines=[]
    for name,v in sorted(w.items()):
        # MLX linear weights are [out,in]. Keep embeddings in [vocab,width].
        transposed=(name.endswith(".weight") and v.ndim==2
                    and name not in ("piece.weight","castle.weight","ep.weight"))
        if transposed: v=v.T
        v=np.ascontiguousarray(v,dtype="<f4")
        v.tofile(out/(name+".f32"))
        lines.append('  ("%s" (%s))' % (name," ".join(map(str,v.shape))))
    (out/"weights.sexp").write_text("(\n"+"\n".join(lines)+"\n)\n")

def norm(x,w,b=None,eps=1e-5):
    if b is None:
        return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)*w
    mean=x.mean(-1,keepdims=True); d=x-mean
    return d/np.sqrt(np.mean(d*d,axis=-1,keepdims=True)+eps)*w+b

def gelu(x):
    # MLX default gelu, Gaussian CDF. Use stdlib erf reference; arrays stay FP32.
    y=np.vectorize(math.erf,otypes=[np.float32])(x*np.float32(1/math.sqrt(2)))
    return np.float32(.5)*x*(1+y)
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-80,80)))
def softmax(x):
    e=np.exp(x-x.max(-1,keepdims=True)); return e/e.sum(-1,keepdims=True)
def forward(w,boards,aux,config=EXPECTED,return_raw=False):
    B=boards.shape[0]; x=w["piece.weight"][boards]+w["square"]
    x=x+(w["castle.weight"][aux[:,0]]+w["ep.weight"][aux[:,1]])[:,None,:]
    d=config["dim"]; h=config["heads"]; hd=d//h; gp=config["gab_pool"]
    gtemplates=config["gab_templates"]; pd=config["policy_dim"]
    sq=np.arange(64); r=sq//8; f=sq%8
    rel_index=(r[:,None]-r[None,:]+7)*15+f[:,None]-f[None,:]+7
    def lin(x,p): return x@w[p+".weight"].T+w.get(p+".bias",0)
    def rms(x,p): return norm(x,w[p+".weight"])
    def ln(x,p): return norm(x,w[p+".weight"],w[p+".bias"])
    for i in range(config["layers"]):
        p=f"blocks.{i}."; y=rms(x,p+"n1")
        q,k,v=lin(y,p+"qkv").reshape(B,64,3,h,hd).transpose(2,0,3,1,4)
        q=rms(q,p+"qn"); k=rms(k,p+"kn")
        z=(lin(y,p+"gab.sq_proj") if config.get("gab_learned_proj")
            else y.reshape(B,64,gp,-1).mean(-1)).reshape(B,64*gp)
        z=ln(gelu(lin(z,p+"gab.compress")),p+"gab.norm1")
        z=ln(gelu(lin(z,p+"gab.mix")).reshape(B,h,gtemplates),p+"gab.norm2")
        bias=lin(z,"templates").reshape(B,h,64,64)
        if config.get("rel_pos_2d"):
            bias=bias+w[p+"rel_pos"][:,rel_index][None]
        a=(softmax((q@k.swapaxes(-1,-2))*np.float32(hd**-.5)+bias)@v).transpose(0,2,1,3).reshape(B,64,d)
        x=x+lin(a,p+"proj")
        g,u=np.split(lin(rms(x,p+"n2"),p+"up"),2,axis=-1)
        x=x+lin(g*sigmoid(g)*u,p+"down")
    x=rms(x,"norm")
    pol=(lin(x,"pq")@lin(x,"pk").transpose(0,2,1)*np.float32(pd**-.5)).reshape(B,4096)
    raw=lin(gelu(lin(gelu(lin(x,"v1")).reshape(B,-1),"v2")),"v3")
    if config.get("wdl"):
        assert raw.shape==(B,3)
        v=(np.logaddexp(raw[:,0]+np.float32(np.log(2)),raw[:,1])
           -np.logaddexp(raw[:,2]+np.float32(np.log(2)),raw[:,1]))
    else: v=raw.reshape(B)
    return (pol,v,raw) if return_raw else (pol,v)

def encode_fen(fen):
    placement,stm,castling,ep=fen.split()[:4]; flip=stm=="b"
    board=np.zeros(64,dtype=np.uint8)
    for rank,row in enumerate(reversed(placement.split("/"))):
        file=0
        for ch in row:
            if ch.isdigit(): file+=int(ch);continue
            mine=ch.isupper()!=flip
            sq=rank*8+file
            board[sq^56 if flip else sq]="PNBRQK".index(ch.upper())+(1 if mine else 7)
            file+=1
    names="kqKQ" if flip else "KQkq"
    c=sum((1<<i) for i,ch in enumerate(names) if ch in castling)
    e=0 if ep=="-" else ord(ep[0])-96
    return board,[c,e]

FENS=[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
    "8/8/8/2k5/8/2K5/3R4/8 b - - 0 1",
    "r2q1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP3PPP/RNBQ1RK1 w - - 0 10",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1",
]
if __name__=="__main__":
    source=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2])
    config=json.loads(source.with_suffix(".json").read_text())
    if config not in (EXPECTED,EXPECTED_5M): raise ValueError("unsupported Pawn config")
    w=read_checkpoint(source);pack(w,out)
    encoded=[encode_fen(f) for f in FENS]
    boards=np.stack([b for b,_ in encoded]);aux=np.array([a for _,a in encoded],dtype=np.uint8)
    pol,v,raw=forward(w,boards,aux,config,return_raw=True)
    raw.astype("<f4").tofile(out/"value-raw.f32")
    boards.tofile(out/"boards.u8");aux.tofile(out/"aux.u8")
    pol.astype("<f4").tofile(out/"policy.f32");v.astype("<f4").tofile(out/"value.f32")
    (out/"fens.txt").write_text("\n".join(FENS)+"\n")
    print("checkpoint SHA256",hashlib.sha256(source.read_bytes()).hexdigest(),"parameters",sum(x.size for x in w.values()))
    print("value logits",v,"policy range",pol.min(),pol.max())
