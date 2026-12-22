"""Build a single CSP-constrained HTML and cross-check the serialized payload."""
import hashlib, json, re, subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
from html.parser import HTMLParser
from math import dist, isfinite
from collections import Counter

CODE=Path(__file__).resolve().parent
ROOT=CODE.parent
W=ROOT/'.work'
html=ROOT/'crossmodal_trajectory_viewer.html'
def load(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def store(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def build():
    doc=(CODE/'viewer.html').read_text()
    for key,f in [('CSS',CODE/'ui.css'),('JS',CODE/'player.js'),('DATA',W/'data.json')]:
        raw=f.read_text().strip()
        if key=='DATA':raw=raw.replace('<','\\u003c')
        assert '</script' not in raw
        doc=doc.replace('@@'+key+'@@',raw)
    html.write_text(doc)
    return doc

class Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.external=[]
        self.ids=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k=='id':self.ids.append(v)
            if k in ('href','src','srcset','poster','action','data') and not v.startswith(('data:','#')):
                self.external.append(v)
def verify(doc):
    parsed=Scan()
    parsed.feed(doc)
    assert not parsed.external and len(set(parsed.ids))==len(parsed.ids)
    assert not re.search(r'https?:|url\((?!#)|@import|fetch\s*\(|XMLHttpRequest|WebSocket|sendBeacon|EventSource|import\s*\(',doc,re.I)
    js=doc.split('<script>')[1].split('</script>')[0]
    assert not set(re.findall(r"\$\('([a-zA-Z0-9]+)'\)",js))-set(parsed.ids)
    subprocess.run(['node','--check','-'],input=js,text=True,check=True)
    data=json.loads(doc.split('type="application/json">')[1].split('</script>')[0])
    parity=load(ROOT/'PARITY_CHECK.json')
    assert parity['passed'] and parity['max_including_html_A']<1e-4
    assert [a['seed'] for a in data]==[14317,642026,642037,642041,642042]
    svgs=0
    results={}
    for c,rec in zip(data,parity['cases'],strict=True):
        assert len(c['frames'])==rec['frames']==(18 if c['pep'] else 51)
        assert rec['key']==c['key']
        for m in c['models']:
            ids=m['fid'];cards=m['cards']
            assert len(m['z'])==len(ids)==len(m['uv'])
            assert set(ids)==set(range(len(cards)))
            assert len({card['color'] for card in cards})==len(cards)
            svg=ET.fromstring(m['svg'])
            assert svg.tag=='svg'
            circles=svg.findall(".//g[@class='targets']/circle")
            assert sorted((int(t.get('data-a')),int(t.get('data-f'))) for t in circles)==list(enumerate(ids))
            assert [t.get('fill') for t in svg.findall(".//g[@class='halo']")]==[q['color'] for q in cards]
            svgs+=1
            for q in cards:
                assert ET.fromstring(q['svg']).tag=='svg' and q['sm'] and q['n']==ids.count(q['id'])
                svgs+=1
        for i,f in enumerate(c['frames']):
            m=c['models'][f['v']]
            assert len(f['x'])==(0 if not c['pep'] and not i else len(m['z']))
            assert all(len(v)==3 and all(map(isfinite,v)) for v in f['x'])
            assert all(0<=u<len(f['x']) and 0<=v<len(c['pocket']['x']) for u,v in f['clash'])
            if c['pep']:
                assert i==f['k'] and abs(f['rmsd']-(sum(dist(x,y)**2 for x,y in zip(f['x'],c['ref']))/len(f['x']))**.5)<1e-5
                assert all(isfinite(f[k]) for k in ['cn','omega','t','flip','e85'])
                if m['ring']:
                    assert len(f['stretches'])==len(m['ring']) and abs(f['worst']-max(f['stretches']))<1e-5
                    a,b=m['closure'][0]
                    assert abs(dist(f['x'][a],f['x'][b])-f['seam'])<2e-5
            else:
                assert all(0<=u<len(f['x']) and 0<=v<len(f['x']) for u,v in f['links'])
        if c['pep']:
            ref=parity['P2']['original_seeds'][c['key']]
            assert ref['captured'] and ref['max_atom_error_A']<1e-4 and ref['display_max_A']<1e-4
        else:
            assert [f['k'] for f in c['frames'][1:19]]==list(range(18))
            assert [q['phase'] for q in c['frames'][1:19]]==['主轨扩散']*18
            assert parity['U1']['sha256']==parity['U1']['sealed_sha256']
            assert sum(bool(f.get('nextStart')) for f in c['frames'])==2
        results[c['key']]=dict(frames=len(c['frames']),stages=dict(Counter(v['phase'] for v in c['frames'])),
            fragments=len(m['cards']),atoms=len(m['z']),pocket_display=len(c['pocket']['x']),pocket_full=c['pocket']['full'])
    assert html.stat().st_size<=5000000
    return dict(html=html.name,bytes=html.stat().st_size,sha256=sha(html),external_resources=parsed.external,
                http_urls=0,connect_src='none',javascript='node --check passed',svg_valid=svgs,cases=results,
                trajectory_frames=sum(len(c['frames']) for c in data),parity_report_sha256=sha(ROOT/'PARITY_CHECK.json'),
                all_five_below_1e_4_A=True,max_display_error_A=parity['max_including_html_A'])
if __name__=='__main__':
    check=verify(build())
    store(W/'static.json',check)
    print(html,check['bytes'],'bytes',check['svg_valid'],'SVGs')
