'''Recompute both sides with m26 peptide.py contact, iRMSD and LRMSD routines.'''
from graft6 import *
from collections import defaultdict
from geometry import omega,signed,length
from replay6 import check_selection
from force6 import BONDI
BB=['N','CA','C','O']
P0=PW
BASELINE='B_GlobalSeqAttn'
def verified(p,h):
    fixed(p,h)
    return p
def parse(text):
    # Identical altloc, model, atom filtering and deduplication as P0.
    atoms = {}
    for l in text.splitlines():
        if l.startswith("ENDMDL"):
            break
        if not l.startswith(("ATOM  ", "HETATM")) or l[16] not in " A":
            continue
        atom = l[12:16].strip()
        if (l[76:78].strip() or atom.strip("0123456789")[0]) in ("H", "D"):
            continue
        atoms.setdefault((l[17:27], atom), l)
    return list(atoms.values())


def coords(lines):
    return np.array([[float(l[k : k + 8]) for k in (30, 38, 46)] for l in lines])


def rms(x, y):
    assert x.shape == y.shape and len(x)
    return float(np.sqrt(np.mean(np.sum((x - y) ** 2, axis=1))))


def fit(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    u, _, v = np.linalg.svd(x.T @ y)
    a = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
    return rms(x @ a, y)


def groups(lines):
    d = defaultdict(dict)
    for i, l in enumerate(lines):
        d[l[17:27]][l[12:16].strip()] = i
    return list(d.values())


def contacts(distance, rec, lig, cut=5.0, bb=False):
    def labels(groups, n):
        out = np.full(n, -1)
        for i, g in enumerate(groups):
            for name, j in g.items():
                if not bb or name in BB:
                    out[j] = i
        return out

    a, b = np.nonzero(distance < cut)
    i, j = labels(rec, len(distance))[a], labels(lig, distance.shape[1])[b]
    return {(int(v), int(w)) for v, w in zip(i, j) if min(v, w) >= 0}


def bbidx(groups):
    return np.array([[g[a] for a in BB] for g in groups], dtype=int)


@lru_cache(80)
def ref(k):
    src = records[k]
    _, dataset, path, pr, li, *_ = src["entry"]
    assert k in records and dataset in ("LNR","CPSea","pepbench")
    atoms = parse(verified(Path(path), src["sha256"]).read_text())
    pp = [l for l in atoms if l[21] in pr and l[17:20].strip() in AA]
    ll = [l for l in atoms if l[21] == li and l[17:20].strip() in list(AA) + ["NME", "ACE", "NH2"]]
    whole = cdist(coords(pp), coords(ll))
    keep = {l[17:27] for l, t in zip(pp, whole.min(1)) if t <= 10}
    prot = [l for l in pp if l[17:27] in keep]
    rec = coords(prot)
    nat = coords(ll)
    gr = groups(prot)
    gl = [g for g in groups(ll) if ll[next(iter(g.values()))][17:20].strip() in AA]
    x = torch.load(verified(P0 / "blind" / (k + ".pt"), graphs[k]), map_location="cpu", weights_only=False)
    assert (
        x.aa == len(gl)
        and x.key == k
        and len(rec) == x.P
        and len(nat) == x.N
        and np.max(abs(nat - x.xyz)) < 1e-4
    )
    world = (x.graph.ref_pos[: x.P].double() @ x.axes.double().T + x.origin.double()).numpy()
    err = rms(rec, world)
    assert err < 1e-4 and abs(rec - world).max() < 1e-4, (k, err)
    native = cdist(rec, nat)
    iface = contacts(native, gr, gl, 10)
    ids = sorted({i for i, j in iface})
    ii = sorted({j for i, j in iface})
    fixedbb = rec[[gr[i][a] for i in ids for a in BB if a in gr[i]]]
    nb = nat[bbidx(gl)]
    ct = contacts(native, gr, gl)
    ctbb = contacts(native, gr, gl, bb=True)
    assert len(ct) > 0 and len(ii) > 0 and len(fixedbb)
    return dict(
        rec=rec,old=x,lig_lines=ll,
        nat=nat,
        gl=gl,
        gr=gr,
        nb=nb,
        iface=ii,
        rb=fixedbb,
        ct=ct,
        ctbb=ctbb,
        check=dict(
            receptor_rmsd=err,
            max_abs=float(abs(rec - world).max()),
            N_rec=len(rec),
            N_lig=len(nat),
            graph=graphs[k],
            pdb=src["sha256"],
            L=len(gl),
            rec_interface=len(ids),
            pep_interface=len(ii),
            missing_rec_bb=len(ids) * 4 - len(fixedbb),
            n_contacts=len(ct),
            n_contacts_bb=len(ctbb),
        ),
    )


def metrics(z, y, gl):
    nb = z["nb"]
    pb = y[bbidx(gl)]
    ca = rms(pb[:, 1], nb[:, 1])
    rev = rms(pb[::-1, 1], nb[:, 1])
    lr = rms(pb.reshape(-1, 3), nb.reshape(-1, 3))

    def interface(b):
        return np.concatenate([z["rb"], b[z["iface"]].reshape(-1, 3)])

    ir = fit(interface(pb), interface(nb))
    dist = cdist(z["rec"], y)

    def recall(native, bb=False):
        pairs = contacts(dist, z["gr"], gl, bb=bb)
        return len(native & pairs) / len(native) if native else None

    fn = recall(z["ct"])
    dq = (fn + 1 / (1 + (ir / 1.5) ** 2) + 1 / (1 + (lr / 8.5) ** 2)) / 3
    return dict(
        CA_RMSD=ca,
        CA_L_RMSD=fit(pb[:, 1], nb[:, 1]),
        BB_LRMSD=lr,
        iRMSD=ir,
        f_nat=fn,
        f_nat_bb=recall(z["ctbb"], True),
        DockQ=dq,
        reverse_CA=rev,
        rev_polarity=int(ca - rev > 1 and rev < 4.0),
        CA_lt2=int(ca < 2),
        CA_lt4=int(ca < 4),
        acceptable=int(dq >= 0.23),
        medium=int(dq >= 0.49),
        high=int(dq >= 0.80),
    )


def assess(z,y,gl,k,seed,arm,x):
    v=metrics(z,y,gl)
    v['CA_internal']=v.pop('CA_L_RMSD')
    v['DockQ_bb']=None if v['f_nat_bb'] is None else v['DockQ']+(v['f_nat_bb']-v['f_nat'])/3
    bb=bbidx(gl)
    ix=[[bb[i,1],bb[i,2],bb[j,0],bb[j,1]] for i,j in x.peptide]
    dihed=omega(y,ix)
    cns=length(y,np.asarray(ix)[:,1:3])
    target=length(z['nat'],z['old'].ix['CN'])
    # Match C-N edges by their residue identities, including the head-to-tail edge.
    assert len(target)==len(cns)
    v['CN_MAE']=float(abs(cns-target).mean())
    v['CN_ideal_MAE']=float(abs(cns-1.329).mean())
    v['omega_plane_deg']=float(abs((dihed+90)%180-90).mean())
    ids=[[r[t] for t in ('CA','N','C','CB')] for r in gl if 'CB' in r]
    signs=signed(y,ids)
    v['CA_flips']=int((signs*signed(z['nat'],z['old'].ix['ca'])<0).sum())
    v['centers']=len(ids)
    v['closure_A']=None;v['closure_err']=None
    if x.links:
        seams=z['old'].ix['seam']
        lookup={j:(i,key) for i,g in enumerate(z['gl']) for key,j in g.items()}
        edges=[[gl[lookup[j][0]][lookup[j][1]] for j in pair] for pair in seams]
        pred=length(y,edges)
        v['closure_A']=float(pred.mean())
        v['closure_err']=float(abs(pred-length(z['nat'],seams)).max())
    def clash(names,indices):
        rr=radii([{'C':6,'N':7,'S':16,'O':8,'P':15}[name[0]] for name in names])
        return soft(torch.tensor(y[indices],dtype=torch.float32),torch.tensor(z['rec'],dtype=torch.float32),rr,x.rp)
    bbsoft=clash(BB*len(gl),bb.flatten())
    heavy=clash([name for g in gl for name in g],[i for g in gl for i in g.values()])
    v.update(soft75=int(bbsoft['pairs75']>0),E85=bbsoft['E85'],pairs75=bbsoft['pairs75'],
        soft75_heavy=int(heavy['pairs75']>0),E85_heavy=heavy['E85'])
    check(all(q is None or np.isfinite(q) for q in v.values()),'nonfinite metrics')
    return dict(model=arm,id=k,seed=seed,L=len(gl),**v)

def bundle(rows):
    y=[];gl=[]
    for d in rows:
        gl.append({k:len(y)+i for i,k in enumerate(d)})
        y.extend(d.values())
    return np.asarray(y),gl

def evaluate(k):
    # Generate all rotamers under the same sealed input boundary as GPU sampling.
    safe.PHASE='blind'
    src=W/'blind'/(k+'.pt')
    fixed(src,inputs[k]['sha'])
    x=torch.load(src,map_location='cpu',weights_only=False)
    verify_input(x)
    poses={}
    for arm in labels:
        for sd in PEP_SEEDS:
            f=W/'replay'/f'{arm}_{k}_{sd}.json'
            fixed(f,files[f.name]);o=read(f)
            check(o['context']==sha(W/'replay/context.json') and (o['id'],o['model'],o['seed'])==(k,arm,sd),'slot')
            heavy,choices=rebuild(x,np.array(o['world']))
            poses[arm,sd]=bundle(heavy)
    safe.PHASE='score'
    z=ref(k)
    rows=[]
    for sd in PEP_SEEDS:
        f=PW/'replay'/f'{BASELINE}_{k}_{sd}.json'
        fixed(f,old_files[f.name]);o=read(f)
        y=np.array(o['world'])
        check((o['row']['id'],o['row']['seed'])==(k,sd) and abs(rms(y,z['nat'])-previous[k,sd])<1e-6,'P5-B archive')
        rows.append(assess(z,y,z['gl'],k,sd,BASELINE,x))
        for label in labels:
            y,gl=poses[label,sd]
            rows.append(assess(z,y,gl,k,sd,label,x))
    return rows

def initialize():
    global files,old_files,previous,labels,records,graphs,inputs
    sel=check_selection()
    completed=read(W/'complete.json')
    fixed(LOCK,completed['selection'])
    check(read(W/'replay/context.json')==dict(selection=sha(LOCK),inputs=sha(W/'blind_inputs.json')),'context')
    inputs=read(W/'blind_inputs.json')
    files={}
    for a in ARMS:
        p=work(a)/'done.json';fixed(p,completed['arms'][a])
        doc=read(p);fixed(LOCK,doc['selection']);files.update(doc['files'])
    check(len(files)==1236 and len(inputs)==103,'blind coverage')
    labels=ARMS+[sel['winner']+'_40']
    safe.PHASE='score'
    fixed(PW/'blind/records.json',read('SPLIT_AUDIT.json')['blind_digest'])
    records=read(PW/'blind/records.json')
    fixed(PW/'blind/meta.json',read(PW/'replay/lock.json')['inputs'])
    graphs=read(PW/'blind/meta.json')
    fixed(P5/'EVAL_P5.json','520c54824eab11465feb02c11936f96f33fbd22e1eaa64292950b4052fa1774b')
    previous={(r[1],r[2]):r[4] for r in read(P5/'EVAL_P5.json')['rows'] if r[0]==BASELINE}
    complete=read(PW/'complete.json')
    fixed(P5/'DECISION_LOCK.json',complete['decision'])
    fixed(PW/'arm2/done.json',complete['arms'][BASELINE])
    old_files=read(PW/'arm2/done.json')['files']
    check(len(previous)==309,'P5-B coverage')

def main():
    import multiprocessing as mp
    initialize()
    rows=[]
    with mp.get_context('fork').Pool(12) as pool:
        for res in pool.imap(evaluate,inputs):rows.extend(res)
    check(len(rows)==1545,'slot count')
    write(W/'metrics.json',rows)
    status('SCORED',rows=len(rows))

if __name__=='__main__':guard(main)
