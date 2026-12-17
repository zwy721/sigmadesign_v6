"""Bare scaffold observations and an SE(3)-invariant, direction-resolved decoration decoder."""
import io, zlib, pickle
from types import SimpleNamespace
from functools import lru_cache
from .prepare import ro,ORIGINAL
from .common import *
from .chemistry import LABELS
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.data import Data
from sigmadock.chem.processing import get_global_interaction_graph
from sigmadock.oracle import HPARAMS
from sigmadesign5.net.connection_decoder import ConnectionLayer,mlp
from sigmadesign5.connection_input import FrozenEncoder
from scipy.spatial.transform import Rotation

def finite(t,name):
    if not torch.isfinite(t).all():raise FloatingPointError(name+' NaN/Inf')
    return t

class Dataset:
    def __init__(self):
        self.audit=read(T/'SPLIT_AUDIT.json')
        assert self.audit['passed'] and not any(self.audit['overlap'].values())
        assert self.audit['cache_sha256']==sha(T/'cache.pkl')
        with (T/'cache.pkl').open('rb') as f:self.parents,self.samples,self.split=pickle.load(f)
        self.db=[ro(ORIGINAL/'official.sqlite'),ro(T/'additional_pockets.sqlite')]
    @lru_cache(maxsize=128)
    def pocket(self,i):
        for db in self.db:
            rec=db.execute('select payload from pockets where sha=?',(self.samples[i]['psha'],)).fetchone()
            if rec:
                return torch.load(io.BytesIO(zlib.decompress(rec[0])),weights_only=True,map_location='cpu')
        raise KeyError(i)

    def obs(self,i,rng=None,move=None,donor=None,zero=False):
        sample=self.samples[i];p=self.parents[sample['g']]
        pack=self.pocket(i if donor is None else donor)
        pg=dict(pack['graph'])
        core=sample['xyz'][p['keep']].astype(np.float64)
        unit=sample['tips'].astype(np.float64)
        pocket=pg['pos'].double().numpy()
        tm=.01
        if rng is not None and rng.random()<.5:
            tm=rng.uniform(.005,.05)
            R=Rotation.from_rotvec(rng.normal(size=3)*tm).as_matrix()
            center=core.mean(0)
            core=(core-center)@R+center+rng.normal(size=3)*(3*tm)
            unit=unit@R
        if move is not None:
            R,tr=move
            core,pocket,unit=core@R+tr,pocket@R+tr,unit@R
        # Protein-only reference axes, computed before FP32 quantization. No target atoms.
        origin=pocket.mean(0)
        x=pocket-origin
        def far(a):
            d=np.linalg.norm(a,axis=1)
            return a[np.flatnonzero(d>=d.max()-1e-6)[0]]/d.max()
        u=far(x)
        v=far(x-(x@u)[:,None]*u)
        axes=np.stack((u,v,np.cross(u,v)),1)
        core=torch.tensor((core-origin)@axes,dtype=torch.float32)
        pg['pos']=torch.tensor(x@axes,dtype=torch.float32)
        unit=torch.tensor(unit@axes,dtype=torch.float32)
        atom=torch.from_numpy(p['atom'])
        N=len(core);P=len(x)
        frag=torch.from_numpy(p['frag'])
        ligand=dict(pos=core,x=torch.from_numpy(p['x']),edge_index=torch.from_numpy(p['edge']).long(),
            edge_attr=torch.from_numpy(p['attr']),edge_entity=torch.full((p['edge'].shape[1],),HPARAMS.get_edge_idx('ligand_bonds')),
            node_entity=torch.full((N,),HPARAMS.get_node_idx('ligand_atom')),mask=torch.ones(N,dtype=torch.bool),
            frag_counter=frag,frag_atom_idx=torch.arange(N),frag_idx_map=frag)
        graph=Data(**get_global_interaction_graph(pg,ligand))
        if zero:
            # Suppress all messages to/from protein before scalar encoding.
            graph.x[:P]=0
            graph.mask[:P]=False
            graph.residue_types=graph.residue_types.clone()
            graph.residue_types[:P]=0
            graph.protein_embeddings={k:torch.zeros_like(v) if v is not None else None for k,v in graph.protein_embeddings.items()}
        finite(graph.ref_pos,'input coordinates')
        finite(graph.x,'input atom features')
        return SimpleNamespace(graph=graph,pocket_pos=pg['pos'],core_pos=core,time=torch.tensor(tm,dtype=torch.float32),
             atom=atom,tip=core[atom]+1.45*unit,ss=torch.from_numpy(p['ss']),occ=torch.from_numpy(p['port_occupied']).float(),
             active=torch.from_numpy(p['active']),dual=torch.from_numpy(p['side']!=0),id=i)

def features(obs,h,zero=False):
    P=len(obs.pocket_pos)
    # Only active sites contribute to loss. Contextual ring atoms remain in self-attention.
    idx=obs.atom
    chem=torch.cat((obs.graph.x[P:][idx],torch.stack((obs.occ,obs.active.float(),obs.dual.float()),1)),1)
    return dict(site=h[P:][idx.to(h.device)],pocket=torch.zeros_like(h[:P]) if zero else h[:P],
        chem=chem,pchem=torch.zeros_like(obs.graph.x[:P]) if zero else obs.graph.x[:P],pos=obs.core_pos[idx],tip=obs.tip,
        ppos=obs.pocket_pos,ss=obs.ss,active=obs.active)

def encode(encoder,obs,zero=False):
    hs=encoder(obs)
    finite(torch.cat(hs),'FrozenEncoder')
    return [features(o,h,zero) for o,h in zip(obs,hs,strict=True)]

class DecorationDecoder(nn.Module):
    def __init__(self,width,dim=256,heads=8,depth=3):
        super().__init__()
        self.register_buffer('scale',torch.tensor([16,4,2,5,4,6,1,1,3,2,1,1,1.]))
        self.register_buffer('centers',torch.linspace(0,16,24))
        self.site=mlp(width+13,dim,dim)
        self.protein=mlp(width+10,dim,dim)
        self.site_bias=mlp(2*24+2,64,heads)
        self.protein_bias=mlp(2*24,64,heads)
        self.layers=nn.ModuleList(ConnectionLayer(dim,heads,dim*4) for _ in range(depth))
        self.readout=nn.Sequential(nn.LayerNorm(dim),mlp(dim,128,len(LABELS)))
    def rbf(self,x,y):
        dist=torch.cdist(x,y,compute_mode='donot_use_mm_for_euclid_dist')
        return torch.exp(-.5*((dist.unsqueeze(-1)-self.centers)/.68).square())
    def forward(self,features):
        dev=self.scale.device
        def padded(k):
            return pad_sequence([r[k] for r in features],batch_first=True).to(dev)
        def bias(b,sizes):
            mask=torch.arange(b.shape[2],device=dev)[None,:]>=torch.tensor(sizes,device=dev)[:,None]
            return b.permute(0,3,1,2).masked_fill(mask[:,None,None,:],-1e6).flatten(0,1)
        z=self.site(torch.cat((padded('site'),padded('chem')/self.scale),-1))
        pocket=self.protein(torch.cat((padded('pocket'),padded('pchem')/self.scale[:10]),-1))
        x,y,q=padded('pos'),padded('tip'),padded('ppos')
        n=x.shape[1]
        pair=torch.stack([nn.functional.pad(r['ss'],(0,0,0,n-len(r['ss']),0,n-len(r['ss']))) for r in features]).to(dev)
        lengths=[len(r['pos']) for r in features]
        ss=bias(self.site_bias(torch.cat([self.rbf(x,x),self.rbf(y,y),pair],-1)),lengths)
        sp=bias(self.protein_bias(torch.cat([self.rbf(x,q),self.rbf(y,q)],-1)),[len(r['ppos']) for r in features])
        for layer in self.layers:z=layer(z,pocket,ss,sp)
        scores=finite(self.readout(z),'decoration logits')
        return torch.cat([s[:l] for s,l in zip(scores,lengths,strict=True)])
