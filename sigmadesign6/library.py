from .common import *
from .identity import official,parents
from .chemistry import *
from sigmadesign.joint.release_templates import load
from sigmadesign.joint.assets import verify_release
from sigmadesign.joint.release_graphs import publication_scripts
import sigmadesign5.templates as tpl
from collections import Counter
import torch, gzip, pickle
from rdkit import rdBase

def prepare():
    rdBase.DisableLog('rdApp.warning')
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    assert sha(Path(tpl.__file__))==sha(M/'code/templates_fixed.py')
    verify_release(L,full=True)
    _,test=official()
    pp,ex=parents(test)
    lib=load(L)
    bank=tpl.TemplateBank(lib)
    clean=torch.load(F/'bodies_clean.pt',map_location='cpu',weights_only=True)
    aliases=read(V/'experiments/2026-12/12/library_label_fix/runs/aliases.json')
    rawids=set(bank.groups)
    assert rawids|{a['key'] for a in aliases}==set(clean)
    extra=set(clean)-rawids
    assert extra=={'1481/C[P@H2]=O'}
    assert len(clean)==3578 and len({k.partition('/')[0] for k in clean})==1722
    body={}
    audit=[]
    tests=Counter()
    for k,ids in bank.groups.items():
        src=ids[0]
        for idx in ids:
            row=lib.rows[idx]
            m=bank.molecules[idx]
            mods=[(mod['anchor'],mod['atom']) for mod in row['modifications']]
            ports=set(p['anchor'] for p in row['ports'])
            assert set(row['bare_atom_indices']).isdisjoint(v for a,v in mods)
            # Compare actual cut occupancy against all possible marked host atoms.
            bare,entries,keep,blocked=strip(m,mods,ports)
            available={i for i,_,n,_ in sites(bare,blocked) if n}
            positive={a for a,_,_ in entries}
            tests['rows']+=1
            tests['ports']+=len(row['ports'])
            tests['ring_port_atoms']+=sum(m.GetAtomWithIdx(i).IsInRing() for i in ports)
            tests['collisions_prevented']+=sum(i in ports and child_id(m,i,j)>0 for i,j in mods)
            tests['failures']+=len(blocked & (available|positive))
            tests['failures']+=sum(keep[i] in ports for i in available|positive)
            audit.append(dict(row=idx,body=k,kind=row['kind'],record_id=row['record_id'],core_id=row['core_id'],
                quality=row['quality_status'],bare=json.dumps(row['bare_atom_indices']),source=json.dumps(row['source_atom_indices']),
                modifications=json.dumps(row['modifications']),port_anchors=json.dumps(sorted(ports)),condition_id=row['condition_id'],
                state_key=row['state_key'],layout_id=row['layout_id'],binding_id=row['binding_id'],conformer_id=row['conformer_id']))
        row=lib.rows[src]
        body[k]=(bank.molecules[src],row['core_id'],tuple((e['anchor'],e['atom']) for e in row['modifications']),src)
    body[next(iter(extra))]=(Chem.MolFromSmiles('C[P@H2]=O'),1481,(),-1)
    table(A/'release_rows.csv',audit)
    write(A/'port_tests.json',tests)
    print(now(),len(body),tests)
    # Candidate qualification counts use only official train parents outside the deny list.
    publication_scripts()
    from slot_codec import decode
    counts=Counter()
    errors=Counter()
    cols=defaultdict(set)
    groups=Counter()
    failed=[]
    for line in gzip.open(L/'library/molecules.jsonl.gz'):
        doc=json.loads(line)
        g=doc['graph_id']
        if g in ex:continue
        assert doc['canonical']==pp[g]['canonical']
        mol=decode(doc)
        slots=doc['slots']
        ports={p['source_anchor'] for s in slots for p in s['ports']}
        pairs=[]
        for s in slots:
            cols['slot'].update(s)
            cols['result'].update(s['result'])
            for p in s['ports']:cols['port'].update(p)
            for mod in s['modifications']:
                cols['modification'].update(mod)
                i,j=mod['source_atoms']
                assert [s['coordinate_atoms'][mod[z]] for z in ('site','atom')]==[i,j]
                assert i in s['core_atoms'] and j not in s['core_atoms']
                if i not in ports and j not in ports and child_id(mol,i,j):pairs.append((i,j))
        for t in set(child_id(mol,i,j) for i,j in pairs):
            sub=[(i,j) for i,j in pairs if child_id(mol,i,j)==t]
            counts[t]+=len(sub)
            groups[t]+=1
            try:
                b,e,_,_=strip(mol,sub,ports)
                rec=smi(restore(b,e))
                if rec!=doc['canonical']: raise ValueError(rec)
            except (RuntimeError,ValueError) as err:
                errors[t]+=len(sub)
                failed.append(dict(graph=g,label=LABELS[t],error=str(err)))
    write(A/'release_fields.json',dict(runtime=sorted(lib.rows[0]),**{k:sorted(v) for k,v in cols.items()}))
    table(A/'candidate_exceptions.csv',failed,['graph','label','error'])
    rates=[dict(id=t,label=LABELS[t],parents=groups[t],occurrences=counts[t],failed=errors[t],rate=1-errors[t]/counts[t]) for t in range(1,len(LABELS))]
    table(A/'candidate_rates.csv',rates)
    print(now(),rates)
    with (D/'tmp/catalog.pkl').open('wb') as fh:pickle.dump(body,fh)
    write(A/'inventory.json',dict(rows=len(audit),bodies=len(body),kinds=Counter(r['kind'] for r in audit),aliases=len(aliases),override=list(extra),excluded_parents=len(ex),train_only_parents=len(pp)-len(ex)))
if __name__=='__main__': prepare()
