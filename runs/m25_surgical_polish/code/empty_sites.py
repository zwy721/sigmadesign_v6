"""U1 decorate routine with the empty ring-site domain handled by empty placement."""
import json
from sampler import (Chem,stereo,store_mol,geom,check,observe,np,place_decor,contact,torch,force6,record)
def decorate(self,s,q,pose,pk,folder):
    # Geometry and logits are shared by D0 and D2. Placement is deterministic.
    out=dict(success=0,valid_bare=0,valid_final=0,bare_success=int(q['success']),added=0,strict=0,
             connected=q.get('connected',0),physical=q.get('physical',0),status='fail_assembly',
             failure=[k for k in ('short','long','bad_direction','n_targets_bad','hard_overlaps',
                                  'nonbond_clashes','pocket_clashes','escaped','excess') if q.get(k)])
    def failed(reason):
        return {d:dict(output=dict(out,failure=out['failure']+[reason]),geometry={},files={}) for d in ['D0','D2']}
    if pose is None:return failed(q['status'])
    if not q['connected']:return failed('disconnected')
    if not q['valid']:return failed('invalid_bare')
    xy=pose['core_A'].numpy()
    sel=pose['output']
    check(sel==self.z.assess.signature(json.loads(q['output'])),'selected graph')
    mol=self.z.assess.compose(s,sel,pose['core_A']).GetMol()
    if Chem.SanitizeMol(mol,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:
        return failed('bare_sanitize')
    bare,_=stereo(mol,xy)
    bare_file=store_mol(bare,pk,folder/'bare.rdmol')
    links=[s.atoms[e].tolist() for e in sel]
    occ={a for pair in links for a in pair}
    prot=s.pk.xyz.numpy()
    out.update(valid_bare=1,bare_contacts=geom(mol,xy,prot,len(xy),links),links=links)
    for atom in mol.GetAtoms():atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    if mol.GetRingInfo().NumRings()==0:
        # The U1 decoration vocabulary only targets ring atoms. There are no logits
        # to evaluate. Retain U1's downstream chemistry, clash and strict gates.
        p=dict(mol=mol.ToBinary(),keep=list(range(len(xy))),atom=[],active=[])
        sample=dict(xyz=xy)
        probs=np.empty((0,6),dtype=np.float32)
        out['no_ring_sites']=True
    else:
        try:
            p,sample,obs=observe(mol,xy,s.f.tolist(),occ,pk)
        except ValueError as ex:
            if str(ex) not in ('Degenerate attachment direction','coincident neighbor'):raise
            out['status']='fail_decoration'
            return failed(str(ex))
        lo,_,features=self.net.production([obs])
        probs=self.net.deco_head(features,lo).softmax(-1).cpu().numpy()
        check(np.isfinite(probs).all(),'nonfinite decoration')
    rows={}
    for d in ('D0','D2'):
        deco,actions,md,xd=place_decor(p,sample,prot,probs,True,None if d=='D0' else s.rp.numpy())
        ct=geom(md,xd,prot,len(xy),links)
        check(ct['new_protein']==ct['new_intra']==ct['added_angles_lt85']==0,'placement')
        outd=dict(out,deco=deco,added=deco['attached'],final_contacts=ct,failure=out['failure'].copy())
        row=rows[d]=dict(output=outd,geometry=dict(bare=contact(s,pose)),files=dict(bare=bare_file))
        if not deco['valid']:
            outd.update(status='fail_decoration')
            outd['failure'].append('invalid_decoration')
            continue
        full,_=stereo(md,xd)
        valid=int(Chem.MolFromSmiles(Chem.MolToSmiles(full)) is not None and len(Chem.GetMolFrags(full))==1)
        if not valid:outd['failure'].append('invalid_final')
        if ct['protein']:outd['failure'].append('absolute_protein_clash')
        if ct['intra']:outd['failure'].append('absolute_intra_clash')
        ok=int(valid and q['success'] and not (ct['protein'] or ct['intra']))
        outd.update(valid_final=valid,success=ok,strict=int(ok and outd['added']>0),
                    status='success' if ok else ('fail_assembly' if not q['success'] else 'fail_final'))
        if valid:
            row['geometry']['full']=force6.soft(torch.from_numpy(xd),s.pk.xyz,force6.radii(force6.elements(full)),s.rp)
            row['files']['full']=store_mol(full,pk,folder/(d+'.rdmol'))
        record(folder/(d+'_actions.json'),actions)
    return rows
