"""RDKit depictions and atom-indexed targets. No image services or downloaded assets."""
import re, math, colorsys
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D as draw
from samples import name, res
from safety import check

def color(i):
    # Distinct hues at adjacent fragment IDs. Alternate lightness across turns.
    h=(.491+i*.38196601125)%1
    rgb=colorsys.hls_to_rgb(h,[.46,.59,.52,.54,.45][i%5],.72)
    return '#%02x%02x%02x'%tuple(round(c*255) for c in rgb)

def ends(b):
    return b.GetBeginAtomIdx(),b.GetEndAtomIdx()

def layout(m):
    m=Chem.Mol(m)
    rdDepictor.Compute2DCoords(m,canonOrient=True,forceRDKit=True)
    if m.GetNumAtoms()<20:return m
    # Compare RDKit's 2D layouts only. Penalize crowding, crossings and excessive aspect ratios.
    choices=[]
    edges=np.array([ends(b) for b in m.GetBonds()])
    for seed in (0,11,97,271,642011):
        if seed:
            rdDepictor.Compute2DCoords(m,canonOrient=True,nFlipsPerSample=6,nSample=55,
                                      sampleSeed=seed,permuteDeg4Nodes=True,forceRDKit=True)
        x=m.GetConformer().GetPositions()[:,:2]
        d=np.linalg.norm(x[:,None]-x[None,:],axis=-1)+np.eye(len(x))*100
        a,b=x[edges.T]
        u,v=b-a,x[None]-a[:,None]
        sign=np.sign(u[:,None,0]*v[:,:,1]-u[:,None,1]*v[:,:,0])
        opposite=sign[:,edges[:,0]]*sign[:,edges[:,1]]<0
        crossings=(opposite&opposite.T).sum()
        penalty=100*crossings+40*np.square(np.maximum(1.17-d,0)).sum()
        for theta in np.arange(-.93,.94,.06):
            c,s=np.cos(theta),np.sin(theta)
            y=x@[[c,s],[-s,c]]
            w,h=np.ptp(y,axis=0)
            choices.append((penalty+max(w,h*1.26)+.06*abs(theta),y))
    best=min(choices,key=lambda t:t[0])[1]
    for i,(a,b) in enumerate(best):m.GetConformer().SetAtomPosition(i,(a,b,0.))
    return m

def draw_raw(m,card=False):
    w,h=(218,130) if card else (1100,880)
    d=draw.MolDraw2DSVG(w,h,-1,-1,True)
    o=d.drawOptions()
    o.clearBackground=False
    o.padding=.115 if card else .065
    o.maxFontSize=26 if card else 39
    o.minFontSize=10 if card else 14
    o.bondLineWidth=2.5 if card else (3.3 if m.GetNumAtoms()<=25 else 2.45)
    o.setAtomPalette({6:(.06,.13,.22),7:(.07,.26,.72),8:(.83,.12,.19),15:(.75,.31,.02),
                      16:(.74,.46,.01),17:(.03,.45,.18),-1:(.06,.13,.22)})
    d.DrawMolecule(layout(m))
    d.FinishDrawing()
    s=d.GetDrawingText().split('<!-- END OF HEADER -->')[-1].split('</svg>')[0]
    s=re.sub(r'(fill-rule:evenodd;|fill-opacity:1;|stroke-opacity:1;?|stroke-linecap:butt;|stroke-linejoin:miter;|stroke-miterlimit:10;|font-style:normal;|font-weight:normal;|font-family:sans-serif;|text-anchor:start;)','',s)
    pos=np.array([(d.GetDrawCoords(i).x,d.GetDrawCoords(i).y) for i in range(m.GetNumAtoms())])
    return s.strip(),pos

def picture(m,fid,bonds,colors):
    base,p=draw_raw(m)
    unit=np.median([np.linalg.norm(p[i]-p[j]) for i,j,*_ in bonds])
    radius=min(42,unit*.365)
    def line(i,j,style,rest='',f=.0):
        (a,b),(c,d)=(p[[i,j]]*(1-f)+p[[j,i]]*f)
        return f'<path d="M{a:.2f} {b:.2f}L{c:.2f} {d:.2f}" class="{style}" {rest}/>'
    halos=[];top=[];hits=[]
    for gid,tint in enumerate(colors):
        bodies=[]
        for i,j,order,typ in bonds:
            if fid[i]==fid[j]==gid:
                bodies.append(line(i,j,'slab',f'stroke-width="{1.91*radius:.1f}"'))
        for i,(a,b) in enumerate(p):
            if fid[i]==gid:
                bodies.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="{radius:.2f}" stroke="none"/>')
                hits.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="{radius*1.18:.2f}" data-f="{gid}" data-a="{i}"/>')
        halos.append(f'<g fill="{tint}" stroke="{tint}" class="halo" data-f="{gid}">'+''.join(bodies)+'</g>')
    for idx,(i,j,order,typ) in enumerate(bonds):
        if typ=='amide':
            halos.append(line(i,j,'protected',f'stroke-width="{max(10,radius*.86):.1f}"'))
        if typ in ['link','phi','psi','cb','side','gold','deco']:
            # Repaint only cut strokes, preserving RDKit's labels, positions and stereochemical wedges.
            if typ=='link':
                base=re.sub(r"<path class='bond-"+str(idx)+r" .*?/>","",base)
                continue
            width=6.5 if typ=='gold' else (4.8 if typ=='deco' else 4)
            dash=max(4,min(10,unit/8))
            top.append(line(i,j,'mark '+typ,f'stroke-width="{width}" stroke-dasharray="{dash:.1f} {dash*.65:.1f}"',.145))
            if typ in ['phi','psi','gold']:
                mid=(p[i]+p[j])*.5
                angle=math.degrees(math.atan2(*(p[j]-p[i])[::-1]))
                top.append(f'<g transform="translate({mid[0]:.2f} {mid[1]:.2f}) rotate({angle:.2f})"><path d="M-2 -6v12 M2 -6v12" class="tick {typ}"/></g>')
    out='<svg viewBox="0 0 1100 880" class="compound" role="img" aria-label="RDKit 分子切割图">'+''.join(halos)+base+''.join(top)
    out+='<g class="live"></g><g class="targets">'+''.join(hits)+'</g></svg>'
    return out,p.round(3).tolist()

def molecule(m,fid,known,lines=None,ix=None,bag=None):
    pep=lines is not None
    fid=list(map(int,fid))
    n=max(fid)+1
    colors=[color(i) if pep else ['#12b9a6','#f29047','#ab76f2','#cd63cd'][i] for i in range(n)]
    check(len(fid)==m.GetNumAtoms() and set(fid)==set(range(n)),'index coverage')
    def pairs(k):return {tuple(sorted(v)) for v in ix[k]} if ix else set()
    amides=pairs('amides')
    ring=pairs('ring_cuts')
    closure=pairs('closure')
    cuts=[];bonds=[]
    for b in m.GetBonds():
        i,j=ends(b)
        edge=tuple(sorted((i,j)))
        typ='amide' if edge in amides else ''
        if fid[i]!=fid[j]:
            cuts.append(b.GetIdx())
            if pep:
                names={name(lines[i]),name(lines[j])}
                typ=('gold' if edge in closure else 'phi' if names=={'N','CA'} else 'psi' if names=={'C','CA'}
                     else 'cb' if names=={'CA','CB'} else 'side')
            else:
                typ='deco' if max(fid[i],fid[j])>=len(bag) else 'link'
        bonds.append([i,j,b.GetBondTypeAsDouble(),typ])
    if pep:
        check(pairs('all_cuts')=={tuple(sorted(ends(m.GetBondWithIdx(i)))) for i in cuts}
              and not (pairs('all_cuts') & amides),'P2 cut mapping')
    capped=Chem.FragmentOnBonds(Chem.Mol(m),cuts,addDummies=False)
    for a in capped.GetAtoms():
        if a.GetAtomicNum() in (6,7,8,16,17) and not a.GetIsAromatic():a.SetNoImplicit(False)
    Chem.SanitizeMol(capped)
    ids=[]
    pieces=Chem.GetMolFrags(capped,asMols=True,fragsMolAtomMapping=ids)
    cards=[None]*n
    for atoms,mol in zip(ids,pieces):
        g=fid[atoms[0]]
        check(all(fid[j]==g for j in atoms) and not cards[g],'single connected fragment')
        cp=Chem.MolFromSmiles(Chem.MolToSmiles(mol,True))
        sm=Chem.MolToSmiles(cp,True)
        if pep:
            role='酰胺刚体' if any(i in atoms and j in atoms for i,j in amides) else (
                 'Cα 枢纽' if any(name(lines[j])=='CA' for j in atoms) else '侧链块')
            residues=list(dict.fromkeys(res(lines[i])+lines[i][22:26].strip() for i in atoms))
            detail=' · '.join(residues)
        else:
            role='裸核' if g<len(bag) else '取代基'
            detail='词表 #'+str(bag[g]) if g<len(bag) else 'D2 · Cl'
        svg='<svg viewBox="0 0 218 130" role="img" aria-label="RDKit 片段">'+draw_raw(cp,True)[0]+'</svg>'
        cards[g]=dict(id=g,n=len(atoms),role=role,detail=detail,sm=sm,hit=sm in known,svg=svg,color=colors[g])
    check(all(cards) and len(set(colors))==len(cards),'fragment colors')
    svg,p=picture(m,fid,bonds,colors)
    return dict(z=[a.GetAtomicNum() for a in m.GetAtoms()],fid=fid,cards=cards,bonds=bonds,svg=svg,uv=p,
                ring=[list(e) for e in sorted(ring)],closure=[list(e) for e in sorted(closure)])
