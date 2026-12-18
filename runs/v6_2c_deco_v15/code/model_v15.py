"""Frozen EMA and the direction decoder. No protein placeholders or cross edges for bare inputs."""
from types import SimpleNamespace
from functools import lru_cache
import io
import zlib

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.data import Data
from sigmadock.chem.processing import get_global_interaction_graph
from sigmadock.oracle import HPARAMS
from sigmadesign6.network import DecorationDecoder as Original, features, finite
from sigmadesign6.common import V,T
import reader


class Pockets:
    def __init__(self):
        self.db = (reader.connect(V/'runs/crossdocked2020/data/train', 'official'),
                   reader.connect(T, 'additional_pockets'))

    @lru_cache(maxsize=256)
    def get(self, digest):
        assert digest and len(digest) == 64
        for db in self.db:
            rec = db.execute('SELECT payload FROM pockets WHERE sha=?', (digest,)).fetchone()
            if rec:
                return torch.load(io.BytesIO(zlib.decompress(rec[0])), weights_only=True, map_location='cpu')
        raise KeyError(digest)


def clean(r):
    a, y = r['active'], r['target_dec']
    assert r['x'].shape[1] == 10 and (r['x'][:,9] == 0).all()
    assert (y[r['port_occupied']] == -100).all() and (y[~a] == -100).all()
    assert a.any() and (y[a] >= 0).all() and (y[a] < 6).all()
    for k in ('x','xyz','tips','attr'):
        if not np.isfinite(r[k]).all():
            raise FloatingPointError((r['id'], k))
    assert np.allclose(np.linalg.norm(r['tips'][a],axis=1), 1, atol=2e-6)


def empty_protein():
    return dict(pos=torch.empty(0,3), x=torch.empty(0,10), edge_index=torch.empty(2,0,dtype=torch.long),
                edge_attr=torch.empty(0,4), edge_entity=torch.empty(0,dtype=torch.long),
                node_entity=torch.empty(0,dtype=torch.long), mask=torch.empty(0,dtype=torch.bool),
                residue_types=torch.empty(0,dtype=torch.long), positional_embeddings=torch.empty(0,32),
                esm_embeddings=None)


def frame(points):
    # Same v6-1 canonicalization with a core-only reference when the pocket is absent.
    origin = points.mean(0)
    x = points - origin
    def far(a):
        d = np.linalg.norm(a,axis=1)
        i = np.flatnonzero(d >= d.max()-1e-6)[0]
        assert d[i] > 1e-8
        return a[i] / d[i]
    u = far(x)
    v = far(x - (x@u)[:,None]*u)
    return origin, np.stack((u,v,np.cross(u,v)),1)


def observe(r, pockets, *, drop=False, rng=None, move=None, replacement=None):
    clean(r)
    bare = drop or r['pocket_sha256'] is None
    if bare:
        pg = empty_protein()
    else:
        pg = dict(replacement if replacement is not None else pockets.get(r['pocket_sha256'])['graph'])
    core, unit = r['xyz'].astype(float), r['tips'].astype(float)
    protein = pg['pos'].double().numpy()
    tm = .01
    if rng is not None and rng.random() < .5:
        tm = rng.uniform(.005,.05)
        rot = Rotation.from_rotvec(rng.normal(size=3)*tm).as_matrix()
        center = core.mean(0)
        core = (core-center)@rot + center + rng.normal(size=3)*(3*tm)
        unit = unit@rot
    if move is not None:
        rot, tr = move
        core, protein, unit = core@rot+tr, protein@rot+tr, unit@rot
    origin, axes = frame(core if bare else protein)
    core = torch.tensor((core-origin)@axes,dtype=torch.float32)
    pg['pos'] = torch.tensor((protein-origin)@axes,dtype=torch.float32)
    unit = torch.tensor(unit@axes,dtype=torch.float32)
    atom = torch.from_numpy(r['atom']).long()
    frag = torch.from_numpy(r['frag']).long()
    n = len(core)
    ligand = dict(pos=core, x=torch.from_numpy(r['x']), edge_index=torch.from_numpy(r['edge']).long(),
                  edge_attr=torch.from_numpy(r['attr']), edge_entity=torch.full((r['edge'].shape[1],),HPARAMS.get_edge_idx('ligand_bonds')),
                  node_entity=torch.full((n,),HPARAMS.get_node_idx('ligand_atom')), mask=torch.ones(n,dtype=torch.bool),
                  frag_counter=frag,frag_atom_idx=torch.arange(n),frag_idx_map=frag)
    graph = Data(**get_global_interaction_graph(pg,ligand))
    if bare:
        assert len(graph.x) == n and len(pg['pos']) == 0
        assert (graph.node_entity == HPARAMS.get_node_idx('ligand_atom')).all()
    for t in (graph.x, graph.ref_pos, graph.edge_attr, pg['positional_embeddings'], unit):
        finite(t,'graph')
    return SimpleNamespace(graph=graph, pocket_pos=pg['pos'],core_pos=core,time=torch.tensor(tm,dtype=torch.float32),
        atom=atom,tip=core[atom]+1.45*unit,ss=torch.from_numpy(r['ss']).float(),occ=torch.from_numpy(r['port_occupied']).float(),
        active=torch.from_numpy(r['active']),dual=torch.from_numpy(r['side']!=0),id=r['id'])


def encode(enc, obs):
    assert not enc.training and not enc.native.model.training
    # Keep the upstream random edge axes repeatable for the same batch, including repeated drops.
    torch.cuda.manual_seed(20261217)
    hs = enc(obs)
    assert all(h.dtype == torch.float32 for h in hs)
    finite(torch.cat(hs),'FrozenEncoder')
    return [features(o,h) for o,h in zip(obs,hs,strict=True)]


class DecorationDecoder(Original):
    def __init__(self,width):
        super().__init__(width,dim=256,heads=8,depth=3)
        self.null_pocket = nn.Parameter(torch.randn(256)*.02)

    def forward(self, rows):
        dev = self.scale.device
        def pad(k,seq=rows):
            return pad_sequence([r[k] for r in seq],batch_first=True).to(dev)
        def bias(b,sizes):
            mask = torch.arange(b.shape[2],device=dev)[None,:] >= torch.tensor(sizes,device=dev)[:,None]
            return b.permute(0,3,1,2).masked_fill(mask[:,None,None,:],-1e6).flatten(0,1)
        z = self.site(torch.cat((pad('site'),pad('chem')/self.scale),-1))
        x,y = pad('pos'),pad('tip')
        b,n = x.shape[:2]
        pair = torch.stack([nn.functional.pad(r['ss'],(0,0,0,n-len(r['ss']),0,n-len(r['ss']))) for r in rows]).to(dev)
        lengths = [len(r['pos']) for r in rows]
        ss = bias(self.site_bias(torch.cat((self.rbf(x,x),self.rbf(y,y),pair),-1)),lengths)
        # No distance calculation or real protein K/V for a bare row. Only key 0 is live.
        sizes = [len(r['ppos']) for r in rows]
        real = [i for i,k in enumerate(sizes) if k]
        m = max(1,max(sizes))
        pocket = self.null_pocket.view(1,1,-1).expand(b,m,-1)
        cross = z.new_zeros(b,n,m,8)
        if real:
            idx = torch.tensor(real,device=dev)
            sub = [rows[i] for i in real]
            q = pad('ppos',sub)
            p = self.protein(torch.cat((pad('pocket',sub),pad('pchem',sub)/self.scale[:10]),-1))
            geom = torch.cat((self.rbf(x[idx],q),self.rbf(y[idx],q)),-1)
            if len(real)==b:
                pocket,cross = p,self.protein_bias(geom)
            else:
                pocket = pocket.index_copy(0,idx,p)
                cross = cross.index_copy(0,idx,self.protein_bias(geom))
        sp = bias(cross,[k or 1 for k in sizes])
        for layer in self.layers:
            z = layer(z,pocket,ss,sp)
        out = finite(self.readout(z),'decoration logits')
        return torch.cat([s[:l] for s,l in zip(out,lengths,strict=True)])

