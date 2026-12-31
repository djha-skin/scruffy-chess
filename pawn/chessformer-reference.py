"""Offline FP32 packer and NumPy reference for azygod/chess-transformer-9m.

MIT upstream https://github.com/azygoss/chess-transformer at
cd54d444998cd2aac854fb2fca02792140ce1e92. Independent numerical reference;
imports only canonical move/board encoding from upstream (not its ML runtime).
"""
import hashlib, json, pathlib, re, struct, sys, math
import numpy as np
import reference as pawnref
from chess_transformer.encoding import encode_fen, IDX_TO_MOVE, POLICY_FROM_SQ, POLICY_TO_SQ, POLICY_PROMO_TYPE

PARAMS=9241158
EXPECTED={"d_model":256,"n_layers":12,"n_heads":8,"d_ff":640,"d_policy":128,"n_value_queries":4,"dropout":0.0,"num_moves":1858}
def read_checkpoint(path):
    data=path.read_bytes(); n=struct.unpack_from("<Q",data)[0]; header=json.loads(data[8:8+n]); w={}
    for name, item in header.items():
        if name=="__metadata__": continue
        assert re.fullmatch(r"[A-Za-z0-9_.]+",name) and ".." not in name
        assert item["dtype"]=="F32"
        a,b=item["data_offsets"]
        assert 0<=a<=b<=len(data)-8-n
        w[name]=np.frombuffer(data[8+n+a:8+n+b],dtype="<f4").reshape(item["shape"]).copy()
    assert sum(x.size for x in w.values())==PARAMS
    return w

def pack(w,out):
    out.mkdir(parents=True,exist_ok=True); manifest=[]
    for name,a in sorted(w.items()):
        if name.endswith(".weight") and a.ndim==2 and name!="piece_emb.weight": a=a.T
        a=np.ascontiguousarray(a,dtype="<f4"); a.tofile(out/(name+".f32"))
        manifest.append('  ("%s" (%s))' % (name," ".join(map(str,a.shape))))
    (out/"weights.sexp").write_text("(\n"+"\n".join(manifest)+"\n)\n")
    # Independent exact geometry ordering (0 standard/queen, 1 N, 2 B, 3 R).
    (out/"moves.sexp").write_text("(\n"+"\n".join(f"({int(a)} {int(b)} {int(c)})" for a,b,c in zip(POLICY_FROM_SQ,POLICY_TO_SQ,POLICY_PROMO_TYPE))+"\n)\n")

def forward(w,boards,aux):
    b=len(boards); d=256; h=8; dh=32
    def lin(x,p): return x@w[p+".weight"].T+w.get(p+".bias",0)
    def rms(x,p): return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-6))*w[p+".weight"]
    x=w["piece_emb.weight"][boards]+w["square_emb"]
    c=((aux[:,0,None]>>np.arange(4))&1).astype(np.float32)
    x=x+lin(c,"castling_proj")[:,None,:]
    for i,ep in enumerate(aux[:,1]):
        if ep: x[i,39+int(ep)]+=w["ep_emb"]
    x=rms(x,"in_norm")
    # 2D rotary embedding: two quarter pairs, one for rank and one for file.
    freq=1/(np.float32(100)**(np.arange(8,dtype=np.float32)/np.float32(8)))
    sq=np.arange(64)
    ar=(sq[:,None]//8)*freq[None]; af=(sq[:,None]%8)*freq[None]
    ang=np.concatenate([ar,ar,af,af],axis=-1).astype(np.float32)
    cos=np.cos(ang);sin=np.sin(ang)
    def rope(y):
        a,b,c,e=np.split(y,4,axis=-1)
        rot=np.concatenate([-b,a,-e,c],axis=-1)
        return y*cos+rot*sin
    for i in range(12):
        p=f"blocks.{i}."
        y=rms(x,p+"norm1")
        q,k,v=lin(y,p+"attn.qkv").reshape(len(boards),64,3,h,dh).transpose(2,0,3,1,4)
        q=rope(rms(q,p+"attn.q_norm")); k=rope(rms(k,p+"attn.k_norm"))
        a=(pawnref.softmax((q@k.swapaxes(-1,-2))*np.float32(dh**-.5))@v).transpose(0,2,1,3).reshape(b,64,d)
        x=x+lin(a,p+"attn.proj")
        g,u=np.split(lin(rms(x,p+"norm2"),p+"ffn.w_gate_up"),2,axis=-1)
        x=x+lin(g*pawnref.sigmoid(g)*u,p+"ffn.w_down")
    x=rms(x,"out_norm")
    q,k=lin(x,"policy_head.q_proj"),lin(x,"policy_head.k_proj")
    p=(q@k.swapaxes(-1,-2))*np.float32(128**-.5)
    p=p[:,POLICY_FROM_SQ,POLICY_TO_SQ]+w["policy_head.move_bias"]
    pf,pt=lin(x,"policy_head.promo_from"),lin(x,"policy_head.promo_to")
    select=POLICY_PROMO_TYPE>0
    p[:,select]+=pf[:,POLICY_FROM_SQ[select],POLICY_PROMO_TYPE[select]-1]+pt[:,POLICY_TO_SQ[select],POLICY_PROMO_TYPE[select]-1]
    k,v=lin(x,"value_head.k_proj"),lin(x,"value_head.v_proj")
    a=pawnref.softmax((w["value_head.queries"]@k.swapaxes(-1,-2))*np.float32(64**-.5))
    hidden=lin((a@v).reshape(b,256),"value_head.fc1"); hidden=hidden*pawnref.sigmoid(hidden)
    raw=lin(hidden,"value_head.fc_wdl")
    val=np.logaddexp(raw[:,0]+np.float32(np.log(2)),raw[:,1])-np.logaddexp(raw[:,2]+np.float32(np.log(2)),raw[:,1])
    cp=np.tanh(lin(hidden,"value_head.fc_cp").reshape(b))
    return p,val,raw,cp

if __name__=="__main__":
    src=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2])
    assert json.loads((src.parent/"config.json").read_text())==EXPECTED
    w=read_checkpoint(src);pack(w,out)
    fens=pawnref.FENS
    encoded=[encode_fen(fen) for fen in fens]
    boards=np.stack([t[0] for t in encoded]);aux=np.asarray([[int(t[1])&15,int(t[1])>>4] for t in encoded],dtype=np.uint8)
    p,v,raw,cp=forward(w,boards,aux)
    for name,x in (("boards.u8",boards),("aux.u8",aux),("policy.f32",p),("value.f32",v),("value-raw.f32",raw),("cp.f32",cp)):
        x.astype(np.uint8 if name.endswith(".u8") else "<f4").tofile(out/name)
    (out/"fens.txt").write_text("\n".join(fens)+"\n")
    print("Checkpoint SHA256",hashlib.sha256(src.read_bytes()).hexdigest(),"parameters",sum(a.size for a in w.values()))
    print("Value",v,"policy range",p.min(),p.max())
