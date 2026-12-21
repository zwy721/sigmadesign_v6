"""U1. One registered Equiformer, its native force block, and four new heads."""
import os
from safety import CKPT, check
from frames import canonical
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.data import Batch
from sigmadock.net.model import EquiformerV2
from sigmadock.diff.denoiser import SigmaDockDenoiser
from sigmadesign.joint.native import native_model_state, read_native_checkpoint
from sigmadesign5.net.connection_decoder import ConnectionDecoder
from sigmadesign5.connection_input import SCALE

M = 2183
BOS, EOS, PAD = M, M + 1, M + 2


class Backbone(EquiformerV2):
    def forward(self, data, t, return_both=False, **kwargs):
        if not return_both:
            return super().forward(data, t, **kwargs)
        # Tap the last normalized l=0 irrep without altering the force path.
        capture = []
        hook = self.norm.register_forward_hook(lambda m, args, y: capture.append(y[:, 0, :]))
        try:
            forces = super().forward(data, t, **kwargs)
        finally:
            hook.remove()
        check(len(capture) == 1 and capture[0].shape == (len(forces), 128), 'scalar layout')
        return forces, capture[0]


class LinkerHead(ConnectionDecoder):
    """New randomly initialized attention stack, binary site edges and joint ports."""
    def __init__(self):
        super().__init__(128, dim=128, layers=3, heads=4, ffn=512)
        self.null_pocket = nn.Parameter(torch.randn(1, 128) * .02)
        self.bond_head[-1] = nn.Linear(128, 2)

    def _project(self, obs, hidden):
        c, p, ss, sp = super()._project(obs, hidden)
        if not len(p):
            p = self.null_pocket
            sp = ss.new_zeros((ss.shape[0], len(c.pos), 1))
        return c, p, ss, sp

    def predict_bonds(self, c):
        a, b = c.obs.layout.pairs.to(c.z.device).T
        def score(i, j):
            return self.bond_head(torch.cat((c.z[i], c.z[j], c.geometry[i, j]), -1))
        return (score(a, b) + score(b, a)) * .5

    def ports(self, c, edges):
        layout = c.obs.layout
        lengths = [len(layout.options[e]) for e in edges]
        opts = torch.cat([layout.options[e] for e in edges])
        pair = layout.pairs[torch.tensor(edges).repeat_interleave(torch.tensor(lengths))]
        scores = []
        for block in torch.cat([pair, opts], 1).split(2048):
            a, b, i, j, bond = block.to(c.z.device).T
            ab = self._template_score(c, a, b, i, j, bond)
            ba = self._template_score(c, b, a, j, i, bond)
            scores.append(.5 * (ab + ba))
        return torch.cat(scores).split(lengths)

    def forward(self, obs, scalars, edges=None):
        cs = super().forward(obs, scalars)
        return [(self.predict_bonds(c), self.ports(c, list(range(len(c.obs.layout.pairs)))
                if edges is None else edges[i])) for i, c in enumerate(cs)]


def soft_ports(obs, edge, tau=.35):
    """Only the observed, already transformed pose is available here."""
    layout = obs.layout
    a, b = layout.site_atom[layout.pairs[edge]]
    i, j = layout.options[edge][:, :2].T
    d2 = (obs.tips[i] - obs.core_pos[b]).square().sum(-1)
    d2 += (obs.tips[j] - obs.core_pos[a]).square().sum(-1)
    return torch.softmax(-(.5 * d2).sqrt() / tau, dim=0)


def link_loss(pred, obs, edges):
    losses = []
    for (logits, ports), o, positives in zip(pred, obs, edges, strict=True):
        y = torch.zeros(len(logits), device=logits.device, dtype=torch.long)
        y[positives] = 1
        ce = F.cross_entropy(logits, y, reduction='none')
        pos = ce[positives].mean()
        edge = pos if len(y) == len(positives) else .5 * (pos + ce[y == 0].mean())
        direct = torch.stack([-(soft_ports(o, e).to(z) * z.log_softmax(0)).sum()
                              for z, e in zip(ports, positives, strict=True)]).mean()
        losses.append(edge + 2 * direct)
    return torch.stack(losses).mean()


class EditorHead(nn.Module):
    def __init__(self, chem, degree):
        super().__init__()
        x = chem.clone().float()
        check(x.shape == (M,270), 'core feature width')
        x[:, :14] = (x[:, :14]-x[:, :14].mean(0))/x[:, :14].std(0).clamp_min(1e-5)
        self.register_buffer('chem', x)
        self.register_buffer('degree', degree.long())
        self.proj = nn.Sequential(nn.Linear(256+270+12,256), nn.LayerNorm(256),
                                  nn.SiLU(), nn.Dropout(.15), nn.Linear(256,192))
        self.context = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            192, 4, 512, .15, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.critic = nn.Linear(192,3)
        self.editor = nn.Linear(192,M)

    def forward(self, scalars, examples):
        seq, deg = [], []
        for h, x in zip(scalars, examples, strict=True):
            chunks = h[len(x.g['pos']):].split(x.sizes)
            pool = torch.stack([torch.cat((v.mean(0), v.amax(0))) for v in chunks])
            seq.append(torch.cat((pool, self.chem[x.bag], x.geo.to(h)), -1))
            deg.extend(x.degrees)
        z = self.proj(pad_sequence(seq, batch_first=True))
        visible = torch.arange(z.size(1),device=z.device)[None] < torch.tensor(
            list(map(len,seq)),device=z.device)[:,None]
        state = self.context(z,src_key_padding_mask=~visible)[visible]
        legal = self.degree[None] >= torch.tensor(deg, device=z.device)[:,None]
        return self.critic(state), self.editor(state).masked_fill(~legal, -1e9)


class DecoHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.probe = nn.Sequential(nn.Linear(18,96), nn.SiLU(), nn.Linear(96,64))
        self.net = nn.Sequential(nn.LayerNorm(128+64), nn.Linear(192,192),
                                 nn.SiLU(), nn.Dropout(.1), nn.Linear(192,6))
        self.register_buffer('weights', torch.tensor([1.,6.,6.,4.673294,3.669537,5.954380]))

    def forward(self, scalars, obs):
        sites = torch.cat([h[len(o.pocket_pos):][o.atom.to(h.device)] for h,o in zip(scalars,obs,strict=True)])
        p = torch.cat([o.probe for o in obs]).to(sites)
        return self.net(torch.cat((sites,self.probe(p)), -1))

    def loss(self, logits, obs):
        target = torch.cat([o.target for o in obs]).to(logits.device)
        ce = F.cross_entropy(logits,target,weight=self.weights)
        clash = torch.cat([o.probe[:,6:11] > 0 for o in obs]).to(logits.device)
        real = torch.cat([torch.full_like(o.target, len(o.pocket_pos)>0) for o in obs]).to(logits.device)
        h = (target==0) & real.bool()
        cost = (logits.softmax(-1)[:,1:]*clash).sum(-1)
        return ce + .5 * (cost*h).sum()/h.sum().clamp_min(1)


class BagHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.null = nn.Parameter(torch.randn(1,128)*.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            128,4,512,.20,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            128,4,512,.20,batch_first=True,norm_first=True),4)
        self.embedding = nn.Embedding(PAD+1,128,padding_idx=PAD)
        self.pos = nn.Parameter(torch.randn(11,128)*.02)
        self.readout = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,M+1))

    def forward(self, pockets, prefixes, drop=None):
        # This input is always from a separate protein-only graph.
        mem = [self.null if drop is not None and drop[j] else h.detach()
               for j,h in enumerate(pockets)]
        src = pad_sequence(mem,batch_first=True)
        dev = src.device
        mask = torch.arange(src.size(1),device=dev)[None] >= torch.tensor(list(map(len,mem)),device=dev)[:,None]
        src = self.enc(src,src_key_padding_mask=mask)
        x = pad_sequence([torch.tensor([BOS]+list(ids),device=dev) for ids in prefixes],
                         batch_first=True,padding_value=PAD)
        n = x.size(1)
        causal = torch.ones(n,n,device=dev,dtype=torch.bool).triu(1)
        return self.readout(self.dec(self.embedding(x)+self.pos[:n],src,tgt_mask=causal,
                                     memory_key_padding_mask=mask,tgt_key_padding_mask=x==PAD))


class UnifiedModel(nn.Module):
    def __init__(self, hp, chem, degree):
        super().__init__()
        self.hp = hp
        config = dict(hp['denoiser_config'], cache_path=os.environ['SIGMADOCK_CACHE'])
        self.denoiser = SigmaDockDenoiser(Backbone(**hp['equiformer_config']), **config)
        self.linker_head = LinkerHead()
        self.editor_head = EditorHead(chem, degree)
        self.deco_head = DecoHead()
        self.bag_head = BagHead()

    @property
    def backbone(self):
        return self.denoiser.model

    @classmethod
    def initial(cls, arr):
        doc = read_native_checkpoint(CKPT)
        hp = doc['hyper_parameters']
        hp = {k:hp[k] for k in ('denoiser_config','equiformer_config','fragment_scaling',
              'trans_score_weight','rot_score_weight','trans_data_weight','rot_data_weight')}
        check([hp[k] for k in ('fragment_scaling','trans_score_weight','rot_score_weight',
              'trans_data_weight','rot_data_weight')]==[1.,2.,.5,0.,0.],'native loss metadata')
        state = native_model_state(doc,ema=True)
        model = cls(hp,torch.from_numpy(arr['feat']),torch.from_numpy(arr['degree']))
        model.backbone.load_state_dict(state,strict=True)
        baseline = EquiformerV2(**hp['equiformer_config'])
        baseline.load_state_dict(state,strict=True)
        return model,baseline.eval().requires_grad_(False)

    @classmethod
    def load(cls, path, device):
        doc = torch.load(path, map_location='cpu', weights_only=False)
        sd = doc['model']
        net = cls(doc['hp'],sd['editor_head.chem'],sd['editor_head.degree'])
        net.load_state_dict(sd,strict=True)
        return net.eval().to(device).requires_grad_(False)

    def forward(self, graph, t, return_both=True):
        return self.backbone(graph,t,return_both=return_both)

    def inputs(self, obs):
        batch = Batch.from_data_list([o.graph.clone() for o in obs])
        pos = batch.ref_pos / SCALE
        batch = self.denoiser._update_batch(batch,pos,pos)
        device = next(self.parameters()).device
        return batch.to(device),torch.stack([o.time for o in obs]).to(device)

    def production(self, obs):
        """Canonical graph, FP32 local forward, atom vectors in the input frame."""
        local, frames = zip(*(canonical(o) for o in obs))
        graph, t = self.inputs(local)
        if self.training:
            f,h = self(graph,t)
        else:
            # Isolate the upstream random edge axes from the sampler stream.
            with torch.random.fork_rng(devices=[t.device.index] if t.is_cuda else []):
                if t.is_cuda:
                    torch.cuda.manual_seed(20261252)
                else:
                    torch.manual_seed(20261252)
                f,h = self(graph,t)
        sizes = [len(o.graph.x) for o in obs]
        world = tuple(basis.world_vector(v) for basis,v in zip(frames,f.split(sizes)))
        return local, world, h.split(sizes)

    def encode(self, obs):
        _,f,h = self.production(obs)
        return f,h
