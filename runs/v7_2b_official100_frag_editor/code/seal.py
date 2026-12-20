"""Seal the public files only. No model, terminal, receptor or scoring cache copied."""
from closed import *
import re,xml.etree.ElementTree as ET
def finish():
    if (R/'ARTIFACTS.sha256').is_file():
        subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)
        return
    lock=sealed()
    report='REPORT_V7_2B_OFFICIAL100_ZH.md'
    index=read('CASE_INDEX.json')
    require(read('FINAL_AUDIT.json')['verified'] and index['n']==5,'final gates')
    require(sha(R/'SCORING.json')==read('DONE_2.json')['scores'] and sha(R/'PAIRED_CI.csv')==read('DONE_3.json')['estimates'] and sha(R/'CASE_INDEX.json')==read('DONE_4.json')['index'],'stage receipts')
    require(len(ET.parse(R/'PAIRED.svg').findall('.//{http://www.w3.org/2000/svg}circle'))==12,'SVG points')
    for target in re.findall(r'\]\(([^)]*)\)',(R/report).read_text()):
        require(target=='ARTIFACTS.sha256' or (R/target).is_file(),'broken link '+target)
    with (R/'PAIRED_CI.csv').open() as f:cis=list(csv.DictReader(f))
    require(sum(q['scope']!='endpoints' for q in cis)==3*3*3*3*5,'score estimands')
    require(len(list((R/'cases').glob('*/*.sdf')))==15,'cases')
    write('DONE_5.json',dict(time=now(),report=sha(R/report),svg=sha(R/'PAIRED.svg'),check=sha(R/'FINAL_AUDIT.json'),contrasts=len(cis)))
    state('5','盲测、复核、配对统计、案例和中文报告均已完成，归档校验见 ARTIFACTS.sha256。','COMPLETE',primary=ACTIVE,decision=sha(R/'DECISION_LOCK.json'))
    paths=[]
    for f in R.rglob('*'):
        rel=f.relative_to(R)
        if not f.is_file() or rel.parts[0]=='logs' or '__pycache__' in rel.parts:continue
        if rel.parts[0].startswith('incident_') and f.name!='RESOLUTION.md':continue
        require(not f.is_symlink() and f.stat().st_size<10_000_000 and f.suffix not in ('.pt','.tmp','.pyc'),'unexpected artifact '+str(rel))
        paths.append(rel)
    write('ARTIFACTS.sha256',''.join(sha(R/k)+'  '+str(k)+'\n' for k in sorted(paths)))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)
if __name__=='__main__':protect('5',finish)
